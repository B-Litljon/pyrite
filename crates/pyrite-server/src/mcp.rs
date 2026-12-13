//! Built-in 18-tool JSON-RPC 2.0 Model Context Protocol (`MCP`) server (`POST /mcp` and `--mcp-stdio`).
//!
//! In plain English, this module exposes Pyrite's entire quantitative falsification workbench to AI
//! coding and research agents over the standard Model Context Protocol (`2024-11-05`). The exact
//! same request dispatcher (`handle_mcp_request`) serves both HTTP `POST /mcp` requests on the live
//! workbench server and headless newline-delimited JSON-RPC 2.0 streams over `stdin`/`stdout`
//! (`run_mcp_stdio`).
//!
//! # Exposed Tool Groups (18 Tools Total)
//!
//! - **Blinded market data & causal indicators (4 tools):** `list_vaults`, `get_bars`,
//!   `list_indicators`, `compute_indicators`.
//! - **Native & JSON-DSL strategy falsification (3 tools):** `list_strategies`,
//!   `create_dsl_strategy`, `run_falsification`.
//! - **External ML feature export & Canary runner execution (5 tools):** `export_is_features`,
//!   `submit_external_experiment`, `register_external_runner`, `list_external_runners`,
//!   `run_external_runner`.
//! - **Hypothesis pre-registration & trial-budget governance (3 tools):** `open_hypothesis`,
//!   `list_hypotheses`, `close_hypothesis`.
//! - **Drawdown forensics & live GUI chart annotation (3 tools):** `get_drawdown_events`,
//!   `investigate_drop_news`, `pin_chart_note`.
//!
//! # Blinding & Anti-P-Hacking Guarantees
//!
//! - **Hard In-Sample (`IS`) ceiling on every agent query:** Every bar, indicator, feature-export,
//!   backtest, chart-pin, and drop-news tool passes `oos_override = None` to `VaultEngine`. An LLM
//!   agent cannot inspect Out-of-Sample holdout data through any MCP tool.
//! - **Shared hypothesis budgets & unified DSR ledger:** Agent-triggered evaluations
//!   (`run_falsification`, `submit_external_experiment`, `run_external_runner`) atomically reserve
//!   a hypothesis trial slot *before* execution (`reserve_hypothesis_trial`) and append to SQLite
//!   `dsr_trials`, ensuring automated LLM search pays the exact same Deflated Sharpe Ratio (`DSR`)
//!   multiple-testing penalty as manual human runs.

use crate::db::{DrawingPoint, DrawingRecord, OpenHypothesisRequest};
use crate::news::{investigate_drop, DropInvestigationRequest};
use crate::runner_exec::{run_external_runner_pipeline, RunExternalRunnerRequest};
use crate::AppState;
use anyhow::{anyhow, Result};
use pyrite_core::export::{export_is_features, FeatureExportRequest};
use pyrite_core::falsification::canary::ExternalRunnerSpec;
use pyrite_core::falsification::dsl::{
    preset_dsl_specs, sanitize_dsl_id, validate_dsl_spec, DslCompiledStrategy, DslStrategySpec,
};
use pyrite_core::falsification::runner::{
    evaluate_external_experiment_with_options, run_falsification_with_strategy_and_history,
    ExternalExperimentRequest, FalsificationRunRequest,
};
use pyrite_core::indicators::IndicatorInstanceRequest;
use pyrite_core::vault::Timeframe;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// Negotiated Model Context Protocol specification version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Inbound JSON-RPC 2.0 request or notification envelope (`id` is `None` for notifications).
#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    #[allow(dead_code)]
    pub jsonrpc: Option<String>,
    #[serde(default)]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

/// Outbound JSON-RPC 2.0 response envelope carrying either `result` or `error` (never both).
#[derive(Debug, Serialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: &'static str,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

/// JSON-RPC 2.0 protocol-level error object (e.g., `-32700` parse error, `-32601` method not found).
#[derive(Debug, Serialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl JsonRpcResponse {
    /// Construct a successful JSON-RPC 2.0 response for request `id`.
    fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    /// Construct a JSON-RPC 2.0 error response with numeric `code` and human-readable `message`.
    fn err(id: Value, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

/// Return the JSON Schema catalog for all 18 Pyrite MCP tools served by `tools/list` and `/api/mcp/info`.
pub fn mcp_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "list_vaults",
            "description": "List all discovered blinded market data vaults, their symbols, timeframes, and hard In-Sample (IS) cutoff dates.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "get_bars",
            "description": "Load strictly In-Sample (IS) OHLCV bars for a vault/symbol/timeframe. Hard-truncated at IS cutoff by default.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "vault_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "timeframe": { "type": "string", "default": "1d" },
                    "start": { "type": "string", "description": "Optional YYYY-MM-DD start date" },
                    "end": { "type": "string", "description": "Optional YYYY-MM-DD end date (clamped to IS cutoff)" },
                    "limit": { "type": "integer", "description": "Max tail bars to return (default 150, max 2000)" }
                },
                "required": ["vault_id", "symbol"]
            }
        }),
        json!({
            "name": "list_indicators",
            "description": "Search Pyrite's 167 causal indicators (Pyrite Core, build-A-bot Lab Features, and all 158 native C TA-Lib indicators).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Optional substring filter (e.g. 'macd', 'bbands', 'cdl', 'kaufman')" },
                    "category": { "type": "string", "description": "Optional exact category filter" }
                }
            }
        }),
        json!({
            "name": "compute_indicators",
            "description": "Compute one or more causal indicators on IS bars and return the tail or date-centered window of values.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "vault_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "timeframe": { "type": "string", "default": "1d" },
                    "instances": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "instance_id": { "type": "string" },
                                "indicator_id": { "type": "string" },
                                "params": { "type": "object" }
                            },
                            "required": ["instance_id", "indicator_id"]
                        }
                    },
                    "tail": { "type": "integer", "default": 30 }
                },
                "required": ["vault_id", "symbol", "instances"]
            }
        }),
        json!({
            "name": "list_strategies",
            "description": "List all built-in pure-Rust strategies, user/LLM-created custom DSL strategies saved in SQLite, and starter DSL presets.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "create_dsl_strategy",
            "description": "Create or update a causal JSON rule DSL strategy in Pyrite SQLite (immediately runnable and visible in the GUI Strategy Builder).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": {
                        "type": "object",
                        "description": "DslStrategySpec JSON object with id, name, indicators, entry_long, exit_long, atr_stop_mult, etc."
                    }
                },
                "required": ["spec"]
            }
        }),
        json!({
            "name": "run_falsification",
            "description": "Execute a built-in OR custom DSL strategy through Pyrite's full IS-blinded walk-forward, DSR, PBO, 2x-friction, and causality kill-gate suite. Saves result so the user can view & replay it in the GUI.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "vault_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "timeframe": { "type": "string", "default": "1d" },
                    "strategy_id": { "type": "string" },
                    "params": { "type": "object" },
                    "slippage_bps": { "type": "number" },
                    "commission_bps": { "type": "number" },
                    "n_folds": { "type": "integer", "default": 4 }
                },
                "required": ["vault_id", "symbol", "strategy_id"]
            }
        }),
        json!({
            "name": "submit_external_experiment",
            "description": "Submit causal bar-by-bar position weights from an externally trained ML/quant model (Python/LightGBM/PyTorch/Rust) to be audited strictly inside IS bounds, scored through Pyrite kill gates, and plotted visually in the Pyrite GUI.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "vault_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "timeframe": { "type": "string", "default": "1d" },
                    "signals": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "time": { "type": "integer", "description": "Unix epoch seconds matching bar time" },
                                "weight": { "type": "number", "description": "Target position weight in [-1.0, 1.0]" }
                            },
                            "required": ["time", "weight"]
                        }
                    },
                    "slippage_bps": { "type": "number", "default": 3.0 },
                    "commission_bps": { "type": "number", "default": 1.0 },
                    "allow_short": { "type": "boolean", "default": false },
                    "n_folds": { "type": "integer", "default": 4 },
                    "notes": { "type": "string" }
                },
                "required": ["title", "vault_id", "symbol", "signals"]
            }
        }),
        json!({
            "name": "get_drawdown_events",
            "description": "Fetch the top severe peak-to-trough drawdown episodes and worst tail-loss dates for a saved experiment run_id (or the latest run if omitted).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": { "type": "string", "description": "Optional run_id; defaults to latest saved run" }
                }
            }
        }),
        json!({
            "name": "investigate_drop_news",
            "description": "Investigate a severe drop date on a vault/symbol: returns causal OHLCV + RSI/NATR/vol_rel context, macro shock matches, and live historical news headlines, with optional auto-pinning of a note onto the chart.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "vault_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "timeframe": { "type": "string", "default": "1d" },
                    "date": { "type": "string", "description": "Target YYYY-MM-DD date within IS bounds" },
                    "window_days": { "type": "integer", "default": 2 },
                    "auto_pin_note": { "type": "boolean", "default": false }
                },
                "required": ["vault_id", "symbol", "date"]
            }
        }),
        json!({
            "name": "pin_chart_note",
            "description": "Pin a persisted text annotation directly onto a specific candle on Brandon's Pyrite chart (stored in SQLite).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "vault_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "timeframe": { "type": "string", "default": "1d" },
                    "date": { "type": "string", "description": "YYYY-MM-DD bar date (or omit if time is supplied)" },
                    "time": { "type": "integer", "description": "Optional exact bar epoch seconds" },
                    "price": { "type": "number", "description": "Optional Y price anchor (defaults to bar high)" },
                    "text": { "type": "string" },
                    "color": { "type": "string", "default": "#f59e0b" }
                },
                "required": ["vault_id", "symbol", "text"]
            }
        }),
        json!({
            "name": "export_is_features",
            "description": "Single Feature Truth exporter: writes IS-blinded OHLCV bars + any requested subset of Pyrite's 167 causal indicators to a local Parquet file + JSON manifest for external Python ML scripts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "vault_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "timeframe": { "type": "string", "default": "1d" },
                    "cutoff_date": { "type": "string", "description": "Optional historical YYYY-MM-DD ceiling (hard-clamped <= IS cutoff)" },
                    "indicators": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "instance_id": { "type": "string" },
                                "indicator_id": { "type": "string" },
                                "params": { "type": "object" }
                            },
                            "required": ["instance_id", "indicator_id"]
                        }
                    }
                },
                "required": ["vault_id", "symbol"]
            }
        }),
        json!({
            "name": "open_hypothesis",
            "description": "Pre-register a research hypothesis with a hard trial budget (default 20) before running candidates. Prevents silent p-hacking.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hypothesis_id": { "type": "string" },
                    "title": { "type": "string" },
                    "thesis": { "type": "string" },
                    "vault_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "timeframe": { "type": "string", "default": "1d" },
                    "target_metric": { "type": "string", "default": "next_bar_return_sign" },
                    "trial_budget": { "type": "integer", "default": 20 }
                },
                "required": ["title", "thesis", "vault_id", "symbol"]
            }
        }),
        json!({
            "name": "list_hypotheses",
            "description": "List pre-registered research hypotheses, their remaining trial budgets, and OPEN/EXHAUSTED/FALSIFIED/ARCHIVED status.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "vault_id": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "close_hypothesis",
            "description": "Close a research hypothesis as FALSIFIED, ARCHIVED, or EXHAUSTED.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hypothesis_id": { "type": "string" },
                    "status": { "type": "string", "enum": ["FALSIFIED", "ARCHIVED", "EXHAUSTED"] }
                },
                "required": ["hypothesis_id", "status"]
            }
        }),
        json!({
            "name": "register_external_runner",
            "description": "Register a language-agnostic deterministic CLI runner (--input, --cutoff, --out, --seed, --mode) so Pyrite can run 2-probe Truncated-Prefix Canary leakage checks.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "runner_id": { "type": "string" },
                    "name": { "type": "string" },
                    "executable": { "type": "string" },
                    "fixed_args": { "type": "array", "items": { "type": "string" } },
                    "working_dir": { "type": "string" },
                    "default_seed": { "type": "integer", "default": 42 },
                    "timeout_secs": { "type": "integer", "default": 300 }
                },
                "required": ["runner_id", "name", "executable"]
            }
        }),
        json!({
            "name": "list_external_runners",
            "description": "List registered language-agnostic external CLI ML runners.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "run_external_runner",
            "description": "Export IS features, execute a registered external ML CLI runner, run Pyrite's 7 kill gates + Gate-first 2-probe Truncated-Prefix Canary (or force_canary=true), record DSR trial & hypothesis budget, and save full autopsy results for GUI replay.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "runner_id": { "type": "string" },
                    "vault_id": { "type": "string" },
                    "symbol": { "type": "string" },
                    "timeframe": { "type": "string", "default": "1d" },
                    "indicators": { "type": "array", "items": { "type": "object" } },
                    "hypothesis_id": { "type": "string" },
                    "slippage_bps": { "type": "number", "default": 3.0 },
                    "commission_bps": { "type": "number", "default": 1.0 },
                    "allow_short": { "type": "boolean", "default": false },
                    "n_folds": { "type": "integer", "default": 4 },
                    "seed": { "type": "integer" },
                    "force_canary": { "type": "boolean", "default": false },
                    "canary_tolerance": { "type": "number", "default": 1e-6 },
                    "notes": { "type": "string" }
                },
                "required": ["title", "runner_id", "vault_id", "symbol"]
            }
        }),
    ]
}

/// Handle a single MCP JSON-RPC 2.0 request across HTTP (`POST /mcp`) or stdio (`--mcp-stdio`).
///
/// Returns `None` for JSON-RPC notifications (omitted `id`), allowing HTTP to reply `202 Accepted`
/// and stdio to emit no response frame. Domain/validation errors during `tools/call` are returned
/// inside a normal MCP tool result with `"isError": true` so LLM clients can self-correct.
pub async fn handle_mcp_request(
    state: &AppState,
    req: JsonRpcRequest,
) -> Option<JsonRpcResponse> {
    let is_notification = req.id.is_none();
    let id = req.id.clone().unwrap_or(Value::Null);

    match req.method.as_str() {
        // Lifecycle notifications require no response frame per JSON-RPC 2.0 / MCP spec.
        "notifications/initialized" | "notifications/cancelled" => None,
        "ping" => {
            if is_notification {
                None
            } else {
                Some(JsonRpcResponse::ok(id, json!({})))
            }
        }
        "initialize" => Some(JsonRpcResponse::ok(
            id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "pyrite-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "instructions": "Pyrite Strategy Falsification Workbench MCP server. All vault queries enforce strict In-Sample (IS) blinding by default. Use run_falsification or submit_external_experiment to test ideas, get_drawdown_events + investigate_drop_news to audit severe drops, and pin_chart_note to annotate candles directly in the user's live GUI."
            }),
        )),
        "tools/list" => Some(JsonRpcResponse::ok(
            id,
            json!({ "tools": mcp_tool_definitions() }),
        )),
        "tools/call" => {
            let tool_name = req
                .params
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = req
                .params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            match dispatch_tool(state, tool_name, args).await {
                Ok(payload) => {
                    let text = serde_json::to_string_pretty(&payload)
                        .unwrap_or_else(|_| payload.to_string());
                    Some(JsonRpcResponse::ok(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "structuredContent": payload,
                            "isError": false
                        }),
                    ))
                }
                Err(e) => Some(JsonRpcResponse::ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": format!("Tool '{}' error: {}", tool_name, e) }],
                        "isError": true
                    }),
                )),
            }
        }
        other => {
            if is_notification {
                None
            } else {
                Some(JsonRpcResponse::err(
                    id,
                    -32601,
                    format!("Method not found: {other}"),
                ))
            }
        }
    }
}

/// Dispatch an individual MCP `tools/call` invocation by `name` against shared `AppState`.
///
/// Enforces IS blinding (`oos_override = None`), offloads blocking Polars/SQLite/falsification work
/// to `tokio::task::spawn_blocking`, and enforces atomic hypothesis budget reservations before runs.
async fn dispatch_tool(state: &AppState, name: &str, args: Value) -> Result<Value> {
    match name {
        "list_vaults" => {
            let vaults = state.vaults.list_vaults();
            Ok(json!({ "vault_count": vaults.len(), "vaults": vaults }))
        }
        "get_bars" => {
            let vault_id = args
                .get("vault_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing vault_id"))?
                .to_string();
            let symbol = args
                .get("symbol")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing symbol"))?
                .to_string();
            let timeframe = args
                .get("timeframe")
                .and_then(|v| v.as_str())
                .unwrap_or("1d")
                .to_string();
            let start = args.get("start").and_then(|v| v.as_str()).map(String::from);
            let end = args.get("end").and_then(|v| v.as_str()).map(String::from);
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(150)
                .clamp(1, 2000) as usize;

            let tf = Timeframe::parse(&timeframe)?;
            let vaults = state.vaults.clone();
            // Load strictly IS-blinded bars (`oos_override = None`) on Tokio's blocking pool,
            // then slice to the requested `limit` (`1..=2000`) so tool responses fit LLM context windows.
            let mut res = tokio::task::spawn_blocking(move || {
                vaults.load_bars(&vault_id, &symbol, tf, start.as_deref(), end.as_deref(), None)
            })
            .await??;

            let total_is_bars = res.bars.len();
            if res.bars.len() > limit {
                res.bars = res.bars[res.bars.len() - limit..].to_vec();
            }
            Ok(json!({
                "vault_id": res.vault_id,
                "symbol": res.symbol,
                "timeframe": timeframe,
                "is_cutoff": res.is_cutoff,
                "truncated_at_is_ceiling": res.truncated_at_is_ceiling,
                "total_is_bars": total_is_bars,
                "returned_bars": res.bars.len(),
                "bars": res.bars
            }))
        }
        "list_indicators" => {
            let q = args
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_lowercase();
            let cat = args
                .get("category")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let list: Vec<_> = state
                .indicators
                .catalog()
                .into_iter()
                .filter(|c| cat.is_empty() || c.category.eq_ignore_ascii_case(cat))
                .filter(|c| {
                    q.is_empty()
                        || c.id.to_lowercase().contains(&q)
                        || c.name.to_lowercase().contains(&q)
                        || c.description.to_lowercase().contains(&q)
                })
                .collect();
            Ok(json!({ "count": list.len(), "indicators": list }))
        }
        "compute_indicators" => {
            let vault_id = args
                .get("vault_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing vault_id"))?
                .to_string();
            let symbol = args
                .get("symbol")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing symbol"))?
                .to_string();
            let timeframe = args
                .get("timeframe")
                .and_then(|v| v.as_str())
                .unwrap_or("1d")
                .to_string();
            let tail = args
                .get("tail")
                .and_then(|v| v.as_u64())
                .unwrap_or(30)
                .clamp(1, 500) as usize;
            let instances: Vec<IndicatorInstanceRequest> = serde_json::from_value(
                args.get("instances")
                    .cloned()
                    .ok_or_else(|| anyhow!("Missing instances"))?,
            )?;
            let tf = Timeframe::parse(&timeframe)?;
            let vaults = state.vaults.clone();
            let inds = state.indicators.clone();
            // Evaluate indicators over the full IS series so warm-up state (EMA/RSI/ATR) is exact,
            // then return only the requested `tail` (`1..=500`) points per output series.
            let mut outputs = tokio::task::spawn_blocking(move || {
                let bar_res = vaults.load_bars(&vault_id, &symbol, tf, None, None, None)?;
                inds.compute_many(&bar_res.bars, &instances)
            })
            .await??;

            for out in &mut outputs {
                for ser in &mut out.series {
                    if ser.points.len() > tail {
                        ser.points = ser.points[ser.points.len() - tail..].to_vec();
                    }
                }
            }
            Ok(json!({ "indicators": outputs }))
        }
        "list_strategies" => {
            let builtin = state.strategies.catalog();
            let custom = state.db.list_custom_strategies()?;
            let presets = preset_dsl_specs();
            Ok(json!({
                "builtin_count": builtin.len(),
                "custom_count": custom.len(),
                "builtin": builtin,
                "custom": custom,
                "dsl_presets": presets
            }))
        }
        "create_dsl_strategy" => {
            let raw_spec = args
                .get("spec")
                .cloned()
                .ok_or_else(|| anyhow!("Missing 'spec' object"))?;
            let mut spec: DslStrategySpec = serde_json::from_value(raw_spec)?;
            spec.id = sanitize_dsl_id(&spec.id);
            validate_dsl_spec(&spec, &state.indicators)?;
            let saved = state.db.upsert_custom_strategy(spec)?;
            Ok(json!({ "saved": true, "strategy": saved }))
        }
        "run_falsification" => {
            let req: FalsificationRunRequest = serde_json::from_value(args)?;
            // Atomically reserve 1 hypothesis trial slot BEFORE running the strategy (anti-TOCTOU).
            let reserved = state
                .db
                .reserve_hypothesis_trial(req.hypothesis_id.as_deref())?;
            let vaults = state.vaults.clone();
            let strats = state.strategies.clone();
            let inds = state.indicators.clone();
            let vault_root = state.config.vault_root.clone();
            let db = state.db.clone();

            let run = tokio::task::spawn_blocking(move || {
                let hist_srs = db.list_vault_selection_srs(&req.vault_id)?;
                let (result, source) = if let Some(strat) = strats.get(&req.strategy_id) {
                    (
                        run_falsification_with_strategy_and_history(
                            &vaults,
                            strat.as_ref(),
                            &vault_root,
                            &req,
                            Some(&hist_srs),
                        )?,
                        "mcp_strategy",
                    )
                } else if let Some(custom) = db.get_custom_strategy(&req.strategy_id)? {
                    let compiled = DslCompiledStrategy::new(custom.spec, inds)?;
                    (
                        run_falsification_with_strategy_and_history(
                            &vaults,
                            &compiled,
                            &vault_root,
                            &req,
                            Some(&hist_srs),
                        )?,
                        "mcp_dsl_strategy",
                    )
                } else {
                    return Err(anyhow!("Unknown strategy_id '{}'", req.strategy_id));
                };

                let summary_val = serde_json::to_value(&result.scorecard)?;
                db.record_strategy_run(
                    &result.run_id,
                    &result.vault_id,
                    &result.symbol,
                    &result.timeframe,
                    &result.strategy_id,
                    &result.params,
                    &result.scorecard.verdict,
                    result.scorecard.sr_annualized,
                    result.scorecard.dsr,
                    result.scorecard.pbo,
                    result.scorecard.max_drawdown,
                    &summary_val,
                )?;
                db.record_dsr_trial(&result, source, reserved)?;
                db.save_experiment_result(&result, source)?;
                Ok::<_, anyhow::Error>(result)
            })
            .await??;

            Ok(json!({
                "run_id": run.run_id,
                "hypothesis_id": run.hypothesis_id,
                "strategy_name": run.strategy_name,
                "vault_id": run.vault_id,
                "symbol": run.symbol,
                "timeframe": run.timeframe,
                "is_cutoff": run.is_cutoff,
                "scorecard": run.scorecard,
                "walk_forward_folds": run.walk_forward_folds,
                "regime_blocks": run.regime_blocks,
                "drawdown_events": run.drawdown_events,
                "gui_hint": "Saved to Pyrite SQLite — click this run in Recent Runs in the Pyrite GUI to plot & replay it."
            }))
        }
        "submit_external_experiment" => {
            let req: ExternalExperimentRequest = serde_json::from_value(args)?;
            // Pre-reserve hypothesis budget slot before evaluating raw external position weights;
            // recorded as `external_unverified` because ad-hoc weights skip the 2-probe CLI Canary.
            let reserved = state
                .db
                .reserve_hypothesis_trial(req.hypothesis_id.as_deref())?;
            let vaults = state.vaults.clone();
            let vault_root = state.config.vault_root.clone();
            let db = state.db.clone();

            let run = tokio::task::spawn_blocking(move || {
                let hist_srs = db.list_vault_selection_srs(&req.vault_id)?;
                let result = evaluate_external_experiment_with_options(
                    &vaults,
                    &vault_root,
                    &req,
                    Some(&hist_srs),
                    None,
                )?;
                let summary_val = serde_json::to_value(&result.scorecard)?;
                db.record_strategy_run(
                    &result.run_id,
                    &result.vault_id,
                    &result.symbol,
                    &result.timeframe,
                    &result.strategy_id,
                    &result.params,
                    &result.scorecard.verdict,
                    result.scorecard.sr_annualized,
                    result.scorecard.dsr,
                    result.scorecard.pbo,
                    result.scorecard.max_drawdown,
                    &summary_val,
                )?;
                db.record_dsr_trial(&result, "external_unverified", reserved)?;
                db.save_experiment_result(&result, "mcp_external_model")?;
                Ok::<_, anyhow::Error>(result)
            })
            .await??;

            Ok(json!({
                "run_id": run.run_id,
                "hypothesis_id": run.hypothesis_id,
                "strategy_name": run.strategy_name,
                "vault_id": run.vault_id,
                "symbol": run.symbol,
                "timeframe": run.timeframe,
                "is_cutoff": run.is_cutoff,
                "canary_audit": run.canary_audit,
                "scorecard": run.scorecard,
                "walk_forward_folds": run.walk_forward_folds,
                "regime_blocks": run.regime_blocks,
                "drawdown_events": run.drawdown_events,
                "gui_hint": "External model audited strictly on IS data and saved to Pyrite SQLite. Note: use register_external_runner + run_external_runner to pass the Truncated-Prefix Canary causality gate."
            }))
        }
        "get_drawdown_events" => {
            let rec = if let Some(run_id) = args.get("run_id").and_then(|v| v.as_str()) {
                state
                    .db
                    .get_experiment_result(run_id)?
                    .ok_or_else(|| anyhow!("No stored experiment found for run_id '{run_id}'"))?
            } else {
                state
                    .db
                    .get_latest_experiment_result()?
                    .ok_or_else(|| anyhow!("No experiment runs stored in SQLite yet"))?
            };
            Ok(json!({
                "run_id": rec.run_id,
                "source": rec.source,
                "vault_id": rec.result.vault_id,
                "symbol": rec.result.symbol,
                "timeframe": rec.result.timeframe,
                "strategy_name": rec.result.strategy_name,
                "is_cutoff": rec.result.is_cutoff,
                "max_drawdown": rec.result.scorecard.max_drawdown,
                "drawdown_events": rec.result.drawdown_events
            }))
        }
        "investigate_drop_news" => {
            let req: DropInvestigationRequest = serde_json::from_value(args)?;
            let report =
                investigate_drop(&state.vaults, &state.indicators, &state.db, &req).await?;
            Ok(serde_json::to_value(report)?)
        }
        "pin_chart_note" => {
            let vault_id = args
                .get("vault_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing vault_id"))?
                .to_string();
            let symbol = args
                .get("symbol")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing symbol"))?
                .to_string();
            let timeframe = args
                .get("timeframe")
                .and_then(|v| v.as_str())
                .unwrap_or("1d")
                .to_string();
            let text = args
                .get("text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing text"))?
                .trim()
                .to_string();
            if text.is_empty() {
                return Err(anyhow!("Note text cannot be empty"));
            }
            let color = args
                .get("color")
                .and_then(|v| v.as_str())
                .unwrap_or("#f59e0b")
                .to_string();
            let opt_time = args.get("time").and_then(|v| v.as_i64());
            let opt_date = args.get("date").and_then(|v| v.as_str()).map(String::from);
            let opt_price = args.get("price").and_then(|v| v.as_f64());

            let tf = Timeframe::parse(&timeframe)?;
            let vaults = state.vaults.clone();
            let v_clone = vault_id.clone();
            let s_clone = symbol.clone();
            // Resolve the note's `(time, price)` anchor strictly against IS-blinded candles:
            // match nearest bar to `time`, first bar `>= date`, or latest IS bar as fallback.
            let (anchor_time, anchor_price, matched_date) =
                tokio::task::spawn_blocking(move || -> Result<(i64, f64, String)> {
                    let bar_res = vaults.load_bars(&v_clone, &s_clone, tf, None, None, None)?;
                    if bar_res.bars.is_empty() {
                        return Err(anyhow!("No IS bars found for {v_clone}/{s_clone}"));
                    }
                    let bar = if let Some(t) = opt_time {
                        bar_res
                            .bars
                            .iter()
                            .min_by_key(|b| (b.time - t).abs())
                            .unwrap()
                    } else if let Some(d) = opt_date {
                        bar_res
                            .bars
                            .iter()
                            .find(|b| b.date_str.as_str() >= d.as_str())
                            .unwrap_or_else(|| bar_res.bars.last().unwrap())
                    } else {
                        bar_res.bars.last().unwrap()
                    };
                    Ok((
                        bar.time,
                        opt_price.unwrap_or(bar.high),
                        bar.date_str.clone(),
                    ))
                })
                .await??;

            let id = format!(
                "mcp_note_{}_{}",
                symbol,
                chrono::Utc::now().timestamp_millis()
            );
            let saved = state.db.upsert_drawing(DrawingRecord {
                id,
                vault_id,
                symbol,
                timeframe: tf.as_str().to_string(),
                tool_type: "note".to_string(),
                points: vec![DrawingPoint {
                    time: anchor_time,
                    price: anchor_price,
                }],
                style: json!({
                    "color": color,
                    "lineWidth": 2,
                    "text": text
                }),
                created_at: String::new(),
                updated_at: String::new(),
            })?;

            Ok(json!({
                "pinned": true,
                "matched_date": matched_date,
                "drawing": saved
            }))
        }
        "export_is_features" => {
            let req: FeatureExportRequest = serde_json::from_value(args)?;
            let vaults = state.vaults.clone();
            let inds = state.indicators.clone();
            let exports_dir = state.config.exports_dir.clone();
            let manifest = tokio::task::spawn_blocking(move || {
                export_is_features(&vaults, &inds, &exports_dir, &req)
            })
            .await??;
            Ok(serde_json::to_value(manifest)?)
        }
        "open_hypothesis" => {
            let req: OpenHypothesisRequest = serde_json::from_value(args)?;
            let rec = state.db.open_hypothesis(req)?;
            Ok(serde_json::to_value(rec)?)
        }
        "list_hypotheses" => {
            let vid = args.get("vault_id").and_then(|v| v.as_str());
            let rows = state.db.list_hypotheses(vid)?;
            Ok(json!({ "count": rows.len(), "hypotheses": rows }))
        }
        "close_hypothesis" => {
            let hid = args
                .get("hypothesis_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing hypothesis_id"))?;
            let status = args
                .get("status")
                .and_then(|v| v.as_str())
                .unwrap_or("ARCHIVED");
            let rec = state.db.close_hypothesis(hid, status)?;
            Ok(serde_json::to_value(rec)?)
        }
        "register_external_runner" => {
            let spec: ExternalRunnerSpec = serde_json::from_value(args)?;
            let rec = state
                .db
                .upsert_external_runner(spec, &state.config.project_root)?;
            Ok(serde_json::to_value(rec)?)
        }
        "list_external_runners" => {
            let rows = state.db.list_external_runners()?;
            Ok(json!({ "count": rows.len(), "runners": rows }))
        }
        "run_external_runner" => {
            let req: RunExternalRunnerRequest = serde_json::from_value(args)?;
            let run = run_external_runner_pipeline(state, req).await?;
            Ok(json!({
                "run_id": run.run_id,
                "hypothesis_id": run.hypothesis_id,
                "strategy_name": run.strategy_name,
                "vault_id": run.vault_id,
                "symbol": run.symbol,
                "timeframe": run.timeframe,
                "is_cutoff": run.is_cutoff,
                "canary_audit": run.canary_audit,
                "scorecard": run.scorecard,
                "walk_forward_folds": run.walk_forward_folds,
                "regime_blocks": run.regime_blocks,
                "drawdown_events": run.drawdown_events,
                "ml_fold_boundaries_count": run.ml_fold_boundaries.len(),
                "gui_hint": "Run audited and stored in Pyrite SQLite — open Pyrite GUI -> Recent Runs to inspect trades, fold boundaries, confidence curve, and severe-drop SHAP drivers."
            }))
        }
        other => Err(anyhow!("Unknown MCP tool '{other}'")),
    }
}

/// Run Pyrite MCP server over `stdin`/`stdout` (newline-delimited JSON-RPC 2.0).
///
/// Reads one JSON-RPC frame per non-empty line from `stdin`, dispatches it through
/// `handle_mcp_request` (emitting `-32700` on malformed JSON), and flushes serialized responses
/// immediately to `stdout`. Notifications produce no output line.
pub async fn run_mcp_stdio(state: AppState) -> Result<()> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader = BufReader::new(stdin).lines();

    while let Some(line) = reader.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<JsonRpcRequest>(trimmed) {
            Ok(req) => handle_mcp_request(&state, req).await,
            Err(e) => Some(JsonRpcResponse::err(
                Value::Null,
                -32700,
                format!("Parse error: {e}"),
            )),
        };
        if let Some(r) = resp {
            let mut out = serde_json::to_string(&r)?;
            out.push('\n');
            stdout.write_all(out.as_bytes()).await?;
            stdout.flush().await?;
        }
    }
    Ok(())
}
