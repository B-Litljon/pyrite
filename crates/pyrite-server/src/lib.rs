//! Core Axum HTTP, WebSocket, and Model Context Protocol (`MCP`) server library for Pyrite.
//!
//! In plain English, `pyrite-server` wires together `pyrite-core`'s blinded market-data vaults,
//! 167 causal technical/microstructure indicators, native & JSON-DSL strategy engines, SQLite
//! persistence (`db`), causal candlestick replay (`replay`), drop-shock news forensics (`news`),
//! isolated external ML subprocess execution (`runner_exec`), and 18-tool JSON-RPC 2.0 MCP dispatch
//! (`mcp`) behind a single local Axum `Router`.
//!
//! # Security & Statistical Blinding Guarantees
//!
//! - **Drive-by browser CSRF & DNS-rebinding defense (`loopback_origin_guard` + `CorsLayer`):**
//!   Every HTTP and WebSocket upgrade request passes through `loopback_origin_guard`, which blocks
//!   any request carrying `Sec-Fetch-Site: cross-site` (`403 Forbidden`) and rejects any HTTP
//!   `Origin` header whose host is not `127.0.0.1`, `localhost`, or `[::1]`. Malicious third-party
//!   tabs open in the user's browser cannot trigger local runner executions or mutate SQLite state,
//!   while local CLI scripts and MCP clients (which omit browser `Origin` headers) work normally.
//! - **Hard In-Sample (`IS`) blinding across all chart & export endpoints:** `/api/bars`,
//!   `/api/indicators/compute`, `/api/export/features`, `/api/investigate/drop`, and `/api/ws/replay`
//!   all load vault data with `oos_override = None`, keeping Out-of-Sample holdout bars sealed away
//!   from interactive charting and feature engineering.
//! - **Pre-execution hypothesis budget enforcement & unified DSR ledger:** Every evaluation route
//!   (`/api/custom-strategies/run`, `/api/falsification/run`, `/api/experiments/external`, and
//!   `/api/experiments/run-external`) reserves a hypothesis trial slot *before* running the model
//!   (mapping exhausted budgets to `409 Conflict`) and records its baseline selection Sharpe into
//!   `dsr_trials` alongside imported legacy `build-A-bot` trials.

/// Embedded SQLite schema, runner path sandbox, hypothesis budgets, and unified DSR ledger.
pub mod db;
/// Built-in 18-tool JSON-RPC 2.0 Model Context Protocol (`MCP`) server (`POST /mcp` & `--mcp-stdio`).
pub mod mcp;
/// In-Sample blinded market drop investigator combining causal indicators, macro shocks, and Google News RSS.
pub mod news;
/// Causal bar-by-bar WebSocket replay state machine (`/api/ws/replay`).
pub mod replay;
/// Sandboxed external CLI runner subprocess pipeline and 2-probe Truncated-Prefix Canary auditor.
pub mod runner_exec;

use axum::{
    extract::{Path as AxumPath, Query, Request, State, WebSocketUpgrade},
    http::{header, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::IntoResponse,
    routing::{delete, get, post},
    Json, Router,
};
use db::{is_budget_exhausted_error, DrawingRecord, OpenHypothesisRequest, PyriteDb};
use mcp::{handle_mcp_request, mcp_tool_definitions, JsonRpcRequest, MCP_PROTOCOL_VERSION};
use news::{investigate_drop, DropInvestigationRequest};
use pyrite_core::artifacts::{list_artifacts, load_artifact};
use pyrite_core::blinding::count_oos_audit_entries;
use pyrite_core::config::PyriteConfig;
use pyrite_core::export::{export_is_features, FeatureExportRequest};
use pyrite_core::falsification::canary::ExternalRunnerSpec;
use pyrite_core::falsification::dsl::{
    preset_dsl_specs, sanitize_dsl_id, validate_dsl_spec, DslCompiledStrategy, DslStrategySpec,
};
use pyrite_core::falsification::runner::{
    evaluate_external_experiment_with_options, run_falsification_with_strategy_and_history,
    ExternalExperimentRequest, FalsificationRunRequest,
};
use pyrite_core::falsification::strategies::{Strategy, StrategyRegistry};
use pyrite_core::indicators::{IndicatorInstanceRequest, IndicatorRegistry};
use pyrite_core::vault::{Timeframe, VaultEngine};
use runner_exec::{run_external_runner_pipeline, RunExternalRunnerRequest};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};

/// Shared, cheaply `Clone`-able server state injected into all Axum handlers and MCP dispatches.
#[derive(Clone)]
pub struct AppState {
    /// Immutable runtime configuration loaded from `pyrite.toml`.
    pub config: Arc<PyriteConfig>,
    /// Discovered market-data vaults enforcing In-Sample (`is_cutoff`) blinding by default.
    pub vaults: Arc<VaultEngine>,
    /// Catalog of 167 causal indicators (Pyrite Core, `build-A-bot` features, and native C TA-Lib).
    pub indicators: Arc<IndicatorRegistry>,
    /// Registry of built-in compiled pure-Rust benchmark and falsification strategies.
    pub strategies: Arc<StrategyRegistry>,
    /// Thread-safe handle to Pyrite's WAL-mode SQLite persistence & DSR trial ledger.
    pub db: PyriteDb,
}

impl AppState {
    /// Discover blinded vaults, open/migrate SQLite, idempotently import legacy `build-A-bot`
    /// baseline selection trials for accurate `DSR` `N`, and initialize default registries.
    pub fn from_config(config: PyriteConfig) -> anyhow::Result<Self> {
        let vaults = VaultEngine::discover(&config)?;
        let db = PyriteDb::open(&config.db_path)?;
        // P4 = Option A: one-time idempotent import of legacy build-A-bot baseline selection trials
        if let Err(e) = db.import_legacy_bab_trials(&config.vault_root) {
            tracing::warn!("Legacy build-A-bot trial import failed (DSR N may be understated): {}", e);
        }
        Ok(Self {
            config: Arc::new(config),
            vaults: Arc::new(vaults),
            indicators: Arc::new(IndicatorRegistry::with_defaults()),
            strategies: Arc::new(StrategyRegistry::with_defaults()),
            db,
        })
    }
}

/// Build the full Axum `Router` hosting `/api/*`, `POST /mcp`, loopback CSRF middleware, CORS,
/// and optional static SPA fallback serving `frontend_dist` (`index.html`).
pub fn build_router(state: AppState) -> Router {
    let frontend_dist = state.config.frontend_dist.clone();
    let index_html = frontend_dist.join("index.html");

    let api = Router::new()
        .route("/health", get(health_handler))
        .route("/vaults", get(list_vaults_handler))
        .route("/bars", get(bars_handler))
        .route("/indicators/catalog", get(indicator_catalog_handler))
        .route("/indicators/compute", post(indicator_compute_handler))
        .route("/strategies/catalog", get(strategy_catalog_handler))
        .route(
            "/custom-strategies",
            get(list_custom_strategies_handler).post(upsert_custom_strategy_handler),
        )
        .route("/custom-strategies/:id", delete(delete_custom_strategy_handler))
        .route("/custom-strategies/run", post(run_custom_strategy_handler))
        .route("/falsification/run", post(run_falsification_handler))
        .route("/falsification/runs", get(list_runs_handler))
        .route("/export/features", post(export_features_handler))
        .route(
            "/hypotheses",
            get(list_hypotheses_handler).post(open_hypothesis_handler),
        )
        .route("/hypotheses/:id/close", post(close_hypothesis_handler))
        .route(
            "/runners",
            get(list_runners_handler).post(upsert_runner_handler),
        )
        .route("/runners/:id", delete(delete_runner_handler))
        .route("/experiments/external", post(submit_external_experiment_handler))
        .route("/experiments/run-external", post(run_external_runner_handler))
        .route("/experiments/:run_id", get(get_experiment_handler))
        .route("/investigate/drop", post(investigate_drop_handler))
        .route("/mcp/info", get(mcp_info_handler))
        .route("/artifacts", get(list_artifacts_handler))
        .route("/artifacts/load", get(load_artifact_handler))
        .route(
            "/drawings",
            get(list_drawings_handler)
                .post(upsert_drawing_handler)
                .delete(clear_drawings_handler),
        )
        .route("/drawings/:id", delete(delete_drawing_handler))
        .route("/layout", get(get_layout_handler).put(save_layout_handler))
        .route("/ws/replay", get(ws_replay_handler));

    // Restrict CORS strictly to loopback origins on default port 8788 plus the active bind port.
    let port = state
        .config
        .bind_addr
        .rsplit_once(':')
        .map(|(_, p)| p)
        .unwrap_or("8788");
    let mut allowed_origins: Vec<HeaderValue> = vec![
        "http://127.0.0.1:8788".parse().unwrap(),
        "http://localhost:8788".parse().unwrap(),
    ];
    for dyn_orig in [
        format!("http://127.0.0.1:{port}"),
        format!("http://localhost:{port}"),
    ] {
        if let Ok(hv) = dyn_orig.parse::<HeaderValue>() {
            if !allowed_origins.contains(&hv) {
                allowed_origins.push(hv);
            }
        }
    }

    let cors = CorsLayer::new()
        .allow_origin(allowed_origins)
        .allow_methods([Method::GET, Method::POST, Method::PUT, Method::DELETE])
        .allow_headers([header::CONTENT_TYPE, header::ACCEPT]);

    let mut app = Router::new()
        .nest("/api", api)
        .route("/mcp", post(mcp_http_handler))
        .with_state(state)
        .layer(middleware::from_fn(loopback_origin_guard))
        .layer(cors);

    // Serve the compiled React SPA when `frontend_dist/index.html` exists on disk.
    if frontend_dist.is_dir() && index_html.is_file() {
        let serve = ServeDir::new(frontend_dist).not_found_service(ServeFile::new(index_html));
        app = app.fallback_service(serve);
    }

    app
}

/// Return `true` iff an HTTP `Origin` header value has `http://` or `https://` scheme and its exact
/// host is `127.0.0.1`, `localhost`, or IPv6 `[::1]` (with or without an explicit `:port`).
fn is_loopback_http_origin(origin: &str) -> bool {
    let Some(rest) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    // Handle bracketed IPv6 loopback (`[::1]` or `[::1]:<port>`).
    if let Some(v6) = host_port.strip_prefix('[') {
        return v6.starts_with("::1]") && (v6.len() == 4 || v6[4..].starts_with(':'));
    }
    // Exact host comparison prevents subdomain prefix spoofing such as `localhost.attacker.tld`.
    let host = host_port.split(':').next().unwrap_or("");
    matches!(host, "127.0.0.1" | "localhost")
}

/// Reject browser cross-origin drive-by requests (`Sec-Fetch-Site: cross-site` or non-loopback `Origin`)
/// while allowing local CLI / MCP requests that omit browser `Origin` headers (B1).
async fn loopback_origin_guard(req: Request, next: Next) -> impl IntoResponse {
    // 1. Modern Fetch Metadata defense: block cross-site browser requests even on simple form POSTs.
    if let Some(sfs) = req
        .headers()
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
    {
        if sfs.eq_ignore_ascii_case("cross-site") {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "error": "Cross-site browser requests are forbidden on Pyrite local server" })),
            )
                .into_response();
        }
    }

    // 2. Origin allowlist defense: when `Origin` is present, require an exact loopback host.
    if let Some(orig_hdr) = req.headers().get(header::ORIGIN) {
        let ok = orig_hdr
            .to_str()
            .map(is_loopback_http_origin)
            .unwrap_or(false);
        if !ok {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "error": "Non-loopback Origin rejected by Pyrite local security guard" })),
            )
                .into_response();
        }
    }

    next.run(req).await
}

/// `GET /api/health` — liveness probe reporting server version, bind address, discovered vault
/// count, OOS audit log entry count, and pure-Rust runtime status.
async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    let vault_count = state.vaults.list_vaults().len();
    let audit_entries = count_oos_audit_entries(&state.config.oos_audit_log);
    Json(json!({
        "status": "ok",
        "app": "pyrite",
        "version": env!("CARGO_PKG_VERSION"),
        "bind_addr": state.config.bind_addr,
        "vault_count": vault_count,
        "oos_audit_entries": audit_entries,
        "python_runtime": false
    }))
}

/// `GET /api/vaults` — list all discovered market-data vaults, symbols, timeframes, and IS cutoffs.
async fn list_vaults_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.vaults.list_vaults())
}

/// Query string parameters for `GET /api/bars`.
#[derive(Deserialize)]
struct BarsQuery {
    vault_id: String,
    symbol: String,
    #[serde(default = "default_tf")]
    timeframe: String,
    #[serde(default)]
    start: Option<String>,
    #[serde(default)]
    end: Option<String>,
}

/// Serde default timeframe (`"1d"`) for chart and strategy requests.
fn default_tf() -> String {
    "1d".to_string()
}

/// `GET /api/bars` — load OHLCV bars for `(vault_id, symbol, timeframe)` strictly truncated at the
/// vault's In-Sample (`is_cutoff`) ceiling (`oos_override = None`).
async fn bars_handler(
    State(state): State<AppState>,
    Query(q): Query<BarsQuery>,
) -> impl IntoResponse {
    let tf = match Timeframe::parse(&q.timeframe) {
        Ok(t) => t,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    };
    let vaults = state.vaults.clone();
    let res = tokio::task::spawn_blocking(move || {
        // Hard IS blinding: oos_override = None by default on all chart queries
        vaults.load_bars(
            &q.vault_id,
            &q.symbol,
            tf,
            q.start.as_deref(),
            q.end.as_deref(),
            None,
        )
    })
    .await;

    match res {
        Ok(Ok(data)) => Json(data).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `GET /api/indicators/catalog` — list metadata and parameter schemas for all 167 causal indicators.
async fn indicator_catalog_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.indicators.catalog())
}

/// JSON request body for `POST /api/indicators/compute`.
#[derive(Deserialize)]
struct IndicatorComputePayload {
    vault_id: String,
    symbol: String,
    #[serde(default = "default_tf")]
    timeframe: String,
    instances: Vec<IndicatorInstanceRequest>,
}

/// `POST /api/indicators/compute` — evaluate one or more causal indicators over strictly IS-blinded bars.
async fn indicator_compute_handler(
    State(state): State<AppState>,
    Json(payload): Json<IndicatorComputePayload>,
) -> impl IntoResponse {
    let tf = match Timeframe::parse(&payload.timeframe) {
        Ok(t) => t,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    };
    let vaults = state.vaults.clone();
    let inds = state.indicators.clone();
    let res = tokio::task::spawn_blocking(move || {
        let bar_res = vaults.load_bars(&payload.vault_id, &payload.symbol, tf, None, None, None)?;
        inds.compute_many(&bar_res.bars, &payload.instances)
    })
    .await;

    match res {
        Ok(Ok(outputs)) => Json(outputs).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `GET /api/strategies/catalog` — return metadata for all built-in pure-Rust strategies merged
/// with valid user/LLM-saved custom JSON-DSL strategies from SQLite.
async fn strategy_catalog_handler(State(state): State<AppState>) -> impl IntoResponse {
    let mut list = state.strategies.catalog();
    if let Ok(customs) = state.db.list_custom_strategies() {
        for c in customs {
            if let Ok(compiled) = DslCompiledStrategy::new(c.spec, state.indicators.clone()) {
                list.push(compiled.meta());
            }
        }
    }
    Json(list)
}

/// `GET /api/custom-strategies` — return saved SQLite custom JSON-DSL strategies plus starter presets.
async fn list_custom_strategies_handler(State(state): State<AppState>) -> impl IntoResponse {
    match state.db.list_custom_strategies() {
        Ok(saved) => Json(json!({
            "saved": saved,
            "presets": preset_dsl_specs()
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// `POST /api/custom-strategies` — sanitize `spec.id`, validate indicator references & rule expressions,
/// and upsert the custom JSON-DSL strategy into SQLite.
async fn upsert_custom_strategy_handler(
    State(state): State<AppState>,
    Json(mut spec): Json<DslStrategySpec>,
) -> impl IntoResponse {
    spec.id = sanitize_dsl_id(&spec.id);
    if let Err(e) = validate_dsl_spec(&spec, &state.indicators) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response();
    }
    match state.db.upsert_custom_strategy(spec) {
        Ok(saved) => Json(saved).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// `DELETE /api/custom-strategies/:id` — remove a saved custom JSON-DSL strategy from SQLite.
async fn delete_custom_strategy_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> impl IntoResponse {
    match state.db.delete_custom_strategy(&id) {
        Ok(deleted) => Json(json!({ "deleted": deleted, "id": id })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// JSON request body for `POST /api/custom-strategies/run`.
#[derive(Deserialize)]
struct RunCustomStrategyPayload {
    pub vault_id: String,
    pub symbol: String,
    #[serde(default = "default_tf")]
    pub timeframe: String,
    pub spec: DslStrategySpec,
    #[serde(default)]
    pub save: bool,
    #[serde(default)]
    pub n_folds: Option<usize>,
    #[serde(default)]
    pub hypothesis_id: Option<String>,
}

/// `POST /api/custom-strategies/run` — validate an inline JSON-DSL strategy, pre-reserve its
/// hypothesis trial slot, optionally save it, run Pyrite's IS-blinded falsification suite, and
/// record the result in `strategy_runs`, `dsr_trials`, and `experiment_results`.
async fn run_custom_strategy_handler(
    State(state): State<AppState>,
    Json(mut payload): Json<RunCustomStrategyPayload>,
) -> impl IntoResponse {
    payload.spec.id = sanitize_dsl_id(&payload.spec.id);
    if let Err(e) = validate_dsl_spec(&payload.spec, &state.indicators) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response();
    }
    // Atomically reserve 1 hypothesis trial slot pre-run; map exhausted budgets to 409 Conflict.
    let reserved = match state
        .db
        .reserve_hypothesis_trial(payload.hypothesis_id.as_deref())
    {
        Ok(r) => r,
        Err(e) => {
            let code = if is_budget_exhausted_error(&e) {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            return (code, Json(json!({ "error": e.to_string() }))).into_response();
        }
    };
    if payload.save {
        if let Err(e) = state.db.upsert_custom_strategy(payload.spec.clone()) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response();
        }
    }

    let vaults = state.vaults.clone();
    let inds = state.indicators.clone();
    let vault_root = state.config.vault_root.clone();
    let db = state.db.clone();

    let res = tokio::task::spawn_blocking(move || {
        // Snapshot prior vault selection SRs BEFORE recording this trial for honest DSR N & variance.
        let hist_srs = db.list_vault_selection_srs(&payload.vault_id)?;
        let compiled = DslCompiledStrategy::new(payload.spec.clone(), inds)?;
        let req = FalsificationRunRequest {
            vault_id: payload.vault_id,
            symbol: payload.symbol,
            timeframe: payload.timeframe,
            strategy_id: payload.spec.id.clone(),
            params: json!({
                "atr_stop_mult": payload.spec.atr_stop_mult,
                "position_size": payload.spec.position_size,
            }),
            slippage_bps: Some(payload.spec.slippage_bps),
            commission_bps: Some(payload.spec.commission_bps),
            n_folds: payload.n_folds,
            hypothesis_id: payload.hypothesis_id,
        };
        let run = run_falsification_with_strategy_and_history(
            &vaults,
            &compiled,
            &vault_root,
            &req,
            Some(&hist_srs),
        )?;
        let summary_val = serde_json::to_value(&run.scorecard)?;
        db.record_strategy_run(
            &run.run_id,
            &run.vault_id,
            &run.symbol,
            &run.timeframe,
            &run.strategy_id,
            &run.params,
            &run.scorecard.verdict,
            run.scorecard.sr_annualized,
            run.scorecard.dsr,
            run.scorecard.pbo,
            run.scorecard.max_drawdown,
            &summary_val,
        )?;
        db.record_dsr_trial(&run, "dsl_strategy", reserved)?;
        db.save_experiment_result(&run, "dsl_strategy")?;
        Ok::<_, anyhow::Error>(run)
    })
    .await;

    match res {
        Ok(Ok(run)) => Json(run).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// `POST /api/falsification/run` — pre-reserve a hypothesis trial slot, execute a built-in Rust
/// strategy or saved custom DSL strategy on IS-blinded vault data using historical vault `DSR` SRs,
/// and persist the run summary, DSR trial, and full autopsy.
async fn run_falsification_handler(
    State(state): State<AppState>,
    Json(req): Json<FalsificationRunRequest>,
) -> impl IntoResponse {
    // Atomically reserve 1 hypothesis trial slot pre-run; map exhausted budgets to 409 Conflict.
    let reserved = match state
        .db
        .reserve_hypothesis_trial(req.hypothesis_id.as_deref())
    {
        Ok(r) => r,
        Err(e) => {
            let code = if is_budget_exhausted_error(&e) {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            return (code, Json(json!({ "error": e.to_string() }))).into_response();
        }
    };
    let vaults = state.vaults.clone();
    let strats = state.strategies.clone();
    let inds = state.indicators.clone();
    let vault_root = state.config.vault_root.clone();
    let db = state.db.clone();

    let res = tokio::task::spawn_blocking(move || {
        // Snapshot prior vault selection SRs BEFORE recording this trial for honest DSR N & variance.
        let hist_srs = db.list_vault_selection_srs(&req.vault_id)?;
        let (run, source) = if let Some(strat) = strats.get(&req.strategy_id) {
            (
                run_falsification_with_strategy_and_history(
                    &vaults,
                    strat.as_ref(),
                    &vault_root,
                    &req,
                    Some(&hist_srs),
                )?,
                "native_strategy",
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
                "dsl_strategy",
            )
        } else {
            return Err(anyhow::anyhow!("Unknown strategy_id '{}'", req.strategy_id));
        };
        let summary_val = serde_json::to_value(&run.scorecard)?;
        db.record_strategy_run(
            &run.run_id,
            &run.vault_id,
            &run.symbol,
            &run.timeframe,
            &run.strategy_id,
            &run.params,
            &run.scorecard.verdict,
            run.scorecard.sr_annualized,
            run.scorecard.dsr,
            run.scorecard.pbo,
            run.scorecard.max_drawdown,
            &summary_val,
        )?;
        db.record_dsr_trial(&run, source, reserved)?;
        db.save_experiment_result(&run, source)?;
        Ok::<_, anyhow::Error>(run)
    })
    .await;

    match res {
        Ok(Ok(run)) => Json(run).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `POST /api/experiments/external` — pre-reserve a hypothesis trial slot and evaluate pre-computed
/// bar-by-bar external model weights strictly within IS bounds (marked `external_unverified` because
/// direct weight uploads bypass the 2-probe CLI Truncated-Prefix Canary).
async fn submit_external_experiment_handler(
    State(state): State<AppState>,
    Json(req): Json<ExternalExperimentRequest>,
) -> impl IntoResponse {
    // Atomically reserve 1 hypothesis trial slot pre-run; map exhausted budgets to 409 Conflict.
    let reserved = match state
        .db
        .reserve_hypothesis_trial(req.hypothesis_id.as_deref())
    {
        Ok(r) => r,
        Err(e) => {
            let code = if is_budget_exhausted_error(&e) {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            return (code, Json(json!({ "error": e.to_string() }))).into_response();
        }
    };
    let vaults = state.vaults.clone();
    let vault_root = state.config.vault_root.clone();
    let db = state.db.clone();

    let res = tokio::task::spawn_blocking(move || {
        // Pass `canary_override = None` so unverified raw weight uploads cannot pass the Canary gate.
        let hist_srs = db.list_vault_selection_srs(&req.vault_id)?;
        let run = evaluate_external_experiment_with_options(
            &vaults,
            &vault_root,
            &req,
            Some(&hist_srs),
            None,
        )?;
        let summary_val = serde_json::to_value(&run.scorecard)?;
        db.record_strategy_run(
            &run.run_id,
            &run.vault_id,
            &run.symbol,
            &run.timeframe,
            &run.strategy_id,
            &run.params,
            &run.scorecard.verdict,
            run.scorecard.sr_annualized,
            run.scorecard.dsr,
            run.scorecard.pbo,
            run.scorecard.max_drawdown,
            &summary_val,
        )?;
        db.record_dsr_trial(&run, "external_unverified", reserved)?;
        db.save_experiment_result(&run, "external_model")?;
        Ok::<_, anyhow::Error>(run)
    })
    .await;

    match res {
        Ok(Ok(run)) => Json(run).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// `POST /api/export/features` — export IS-blinded OHLCV bars plus requested causal indicators to
/// a local Parquet file alongside a SHA-256-verified JSON manifest (Single Feature Truth exporter).
async fn export_features_handler(
    State(state): State<AppState>,
    Json(req): Json<FeatureExportRequest>,
) -> impl IntoResponse {
    let vaults = state.vaults.clone();
    let inds = state.indicators.clone();
    let exports_dir = state.config.exports_dir.clone();
    let res = tokio::task::spawn_blocking(move || {
        export_is_features(&vaults, &inds, &exports_dir, &req)
    })
    .await;
    match res {
        Ok(Ok(manifest)) => Json(manifest).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// Query parameters for `GET /api/hypotheses`.
#[derive(Deserialize)]
struct HypothesesQuery {
    #[serde(default)]
    vault_id: Option<String>,
}

/// `GET /api/hypotheses` — list pre-registered research hypotheses and remaining trial budgets.
async fn list_hypotheses_handler(
    State(state): State<AppState>,
    Query(q): Query<HypothesesQuery>,
) -> impl IntoResponse {
    match state.db.list_hypotheses(q.vault_id.as_deref()) {
        Ok(rows) => Json(rows).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// `POST /api/hypotheses` — pre-register a new `OPEN` research hypothesis with a fixed trial cap.
async fn open_hypothesis_handler(
    State(state): State<AppState>,
    Json(req): Json<OpenHypothesisRequest>,
) -> impl IntoResponse {
    match state.db.open_hypothesis(req) {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// JSON body for `POST /api/hypotheses/:id/close`.
#[derive(Deserialize)]
struct CloseHypothesisPayload {
    #[serde(default = "default_close_status")]
    status: String,
}

/// Serde default terminal status (`"ARCHIVED"`) when closing a hypothesis.
fn default_close_status() -> String {
    "ARCHIVED".to_string()
}

/// `POST /api/hypotheses/:id/close` — seal a hypothesis as `FALSIFIED`, `ARCHIVED`, or `EXHAUSTED`.
async fn close_hypothesis_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Json(payload): Json<CloseHypothesisPayload>,
) -> impl IntoResponse {
    match state.db.close_hypothesis(&id, &payload.status) {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `GET /api/runners` — list all registered language-agnostic external CLI ML runners.
async fn list_runners_handler(State(state): State<AppState>) -> impl IntoResponse {
    match state.db.list_external_runners() {
        Ok(rows) => Json(rows).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// `POST /api/runners` — sandbox-validate and register/update an external CLI runner in SQLite.
async fn upsert_runner_handler(
    State(state): State<AppState>,
    Json(spec): Json<ExternalRunnerSpec>,
) -> impl IntoResponse {
    match state
        .db
        .upsert_external_runner(spec, &state.config.project_root)
    {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `DELETE /api/runners/:id` — remove a registered external CLI runner by `runner_id`.
async fn delete_runner_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> impl IntoResponse {
    match state.db.delete_external_runner(&id) {
        Ok(deleted) => Json(json!({ "deleted": deleted, "runner_id": id })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// `POST /api/experiments/run-external` — run the full Phase 2C external runner pipeline (atomic
/// budget reservation, SHA-256 IS feature export, isolated subprocess execution, Gate-first 2-probe
/// Truncated-Prefix Canary, and unified DSR + autopsy persistence).
async fn run_external_runner_handler(
    State(state): State<AppState>,
    Json(req): Json<RunExternalRunnerRequest>,
) -> impl IntoResponse {
    match run_external_runner_pipeline(&state, req).await {
        Ok(run) => Json(run).into_response(),
        Err(e) => {
            let status = if is_budget_exhausted_error(&e) {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            (status, Json(json!({ "error": e.to_string() }))).into_response()
        }
    }
}

/// `GET /api/experiments/:run_id` — fetch a complete stored `FalsificationRunResult` autopsy for GUI visualization.
async fn get_experiment_handler(
    State(state): State<AppState>,
    AxumPath(run_id): AxumPath<String>,
) -> impl IntoResponse {
    match state.db.get_experiment_result(&run_id) {
        Ok(Some(rec)) => Json(rec).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Experiment '{}' not found", run_id) })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

/// `POST /api/investigate/drop` — run IS-blinded technical, macro-calendar, and Google News RSS
/// drop forensics around a target candle date (with optional chart note auto-pinning).
async fn investigate_drop_handler(
    State(state): State<AppState>,
    Json(req): Json<DropInvestigationRequest>,
) -> impl IntoResponse {
    match investigate_drop(&state.vaults, &state.indicators, &state.db, &req).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `GET /api/mcp/info` — return connection metadata (HTTP endpoint, `--mcp-stdio` command/args,
/// protocol version, and tool names) so the GUI can render copy-paste MCP client configs.
async fn mcp_info_handler(State(state): State<AppState>) -> impl IntoResponse {
    let tools = mcp_tool_definitions();
    let http_url = format!("http://{}/mcp", state.config.bind_addr);
    let exe_path = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "target/release/pyrite-server".to_string());
    let cfg_path = state.config.project_root.join("pyrite.toml");
    Json(json!({
        "name": "pyrite-mcp",
        "protocol_version": MCP_PROTOCOL_VERSION,
        "http_endpoint": http_url,
        "stdio_command": exe_path,
        "stdio_args": ["--mcp-stdio", "--config", cfg_path.display().to_string()],
        "tool_count": tools.len(),
        "tools": tools.iter().filter_map(|t| t.get("name").and_then(|n| n.as_str())).collect::<Vec<_>>()
    }))
}

/// `POST /mcp` — JSON-RPC 2.0 HTTP transport endpoint for Pyrite's 18-tool MCP server.
///
/// Replies `200 OK` with a JSON-RPC envelope for requests and `202 Accepted` for notifications.
async fn mcp_http_handler(
    State(state): State<AppState>,
    Json(req): Json<JsonRpcRequest>,
) -> impl IntoResponse {
    match handle_mcp_request(&state, req).await {
        Some(resp) => (StatusCode::OK, Json(resp)).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

/// Query parameters for `GET /api/falsification/runs`.
#[derive(Deserialize)]
struct RunsQuery {
    #[serde(default)]
    vault_id: Option<String>,
    #[serde(default = "default_limit")]
    limit: usize,
}

/// Serde default row limit (`25`) for Recent Runs history queries.
fn default_limit() -> usize {
    25
}

/// `GET /api/falsification/runs` — list up to `100` recent strategy run summaries from SQLite.
async fn list_runs_handler(
    State(state): State<AppState>,
    Query(q): Query<RunsQuery>,
) -> impl IntoResponse {
    match state.db.list_strategy_runs(q.vault_id.as_deref(), q.limit.min(100)) {
        Ok(rows) => Json(rows).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `GET /api/artifacts` — discover legacy tournament/research JSON artifacts configured on disk.
async fn list_artifacts_handler(State(state): State<AppState>) -> impl IntoResponse {
    let cfg = state.config.clone();
    match tokio::task::spawn_blocking(move || list_artifacts(&cfg)).await {
        Ok(list) => Json(list).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// Query parameter `{ id }` for `GET /api/artifacts/load`.
#[derive(Deserialize)]
struct LoadArtifactQuery {
    id: String,
}

/// `GET /api/artifacts/load` — load and parse a single discovered research artifact by `id`.
async fn load_artifact_handler(
    State(state): State<AppState>,
    Query(q): Query<LoadArtifactQuery>,
) -> impl IntoResponse {
    let cfg = state.config.clone();
    let vaults = state.vaults.clone();
    match tokio::task::spawn_blocking(move || load_artifact(&cfg, &vaults, &q.id)).await {
        Ok(Ok(art)) => Json(art).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// Chart scope query parameters `(vault_id, symbol, timeframe)` for `GET /api/drawings` and `DELETE /api/drawings`.
#[derive(Deserialize)]
struct DrawingsScopeQuery {
    vault_id: String,
    symbol: String,
    timeframe: String,
}

/// `GET /api/drawings` — list persisted chart annotations/drawings for `(vault_id, symbol, timeframe)`.
async fn list_drawings_handler(
    State(state): State<AppState>,
    Query(q): Query<DrawingsScopeQuery>,
) -> impl IntoResponse {
    match state.db.list_drawings(&q.vault_id, &q.symbol, &q.timeframe) {
        Ok(rows) => Json(rows).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `POST /api/drawings` — create or update a persisted chart drawing or pinned candle note in SQLite.
async fn upsert_drawing_handler(
    State(state): State<AppState>,
    Json(drawing): Json<DrawingRecord>,
) -> impl IntoResponse {
    match state.db.upsert_drawing(drawing) {
        Ok(saved) => Json(saved).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `DELETE /api/drawings/:id` — delete a single chart drawing by `id`.
async fn delete_drawing_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> impl IntoResponse {
    match state.db.delete_drawing(&id) {
        Ok(deleted) => Json(json!({ "deleted": deleted, "id": id })).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `DELETE /api/drawings` — clear all drawings scoped to `(vault_id, symbol, timeframe)`.
async fn clear_drawings_handler(
    State(state): State<AppState>,
    Query(q): Query<DrawingsScopeQuery>,
) -> impl IntoResponse {
    match state.db.clear_drawings(&q.vault_id, &q.symbol, &q.timeframe) {
        Ok(count) => Json(json!({ "deleted_count": count })).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// Query parameter `{ key }` for `GET /api/layout` and `PUT /api/layout`.
#[derive(Deserialize)]
struct LayoutQuery {
    #[serde(default = "default_layout_key")]
    key: String,
}

/// Serde default workspace layout key (`"default"`).
fn default_layout_key() -> String {
    "default".to_string()
}

/// `GET /api/layout` — fetch a persisted UI workspace layout JSON object (or `null` if unset).
async fn get_layout_handler(
    State(state): State<AppState>,
    Query(q): Query<LayoutQuery>,
) -> impl IntoResponse {
    match state.db.get_layout(&q.key) {
        Ok(Some(v)) => Json(v).into_response(),
        Ok(None) => Json(Value::Null).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `PUT /api/layout` — save a UI workspace layout JSON payload under `key` in SQLite.
async fn save_layout_handler(
    State(state): State<AppState>,
    Query(q): Query<LayoutQuery>,
    Json(payload): Json<Value>,
) -> impl IntoResponse {
    match state.db.save_layout(&q.key, &payload) {
        Ok(()) => Json(json!({ "saved": true, "key": q.key })).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

/// `GET /api/ws/replay` — upgrade an HTTP connection to a causal bar-by-bar replay WebSocket.
async fn ws_replay_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    let vaults = state.vaults.clone();
    let inds = state.indicators.clone();
    ws.on_upgrade(move |socket| replay::handle_replay_socket(socket, vaults, inds))
}
