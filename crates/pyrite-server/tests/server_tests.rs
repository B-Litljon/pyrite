//! Integration, protocol, and adversarial security test suite for `pyrite-server`.
//!
//! Plain-English Summary:
//!   Exercises Pyrite's Axum HTTP/WebSocket router, SQLite persistence layer, dual-transport
//!   18-tool MCP server, subprocess runner sandbox, and Truncated-Prefix Canary pipeline:
//!     - SQLite persistence across restarts for drawings, UI layouts, and strategy run summaries.
//!     - Causal WebSocket bar-by-bar replay (zero future bars sent ahead of `cursor`, IS clamping).
//!     - MCP JSON-RPC 2.0 `initialize`, `tools/list` (18 tools), custom DSL creation, falsification,
//!       and IS-blinded Severe-Drop macro/news investigation with automatic chart note pinning.
//!     - Phase 2 legacy `build-A-bot` DSR trial import, hypothesis budgets, and 2-probe (`60%`/`80%`)
//!       Truncated-Prefix Canary catching lookahead drift (`FAILED_LEAKAGE`) vs passing causal runs.
//!     - Adversarial hardening (`B1`, `W2`, `W3`, `W5`, `W6`): cross-origin `403 Forbidden` CSRF guard,
//!       shell/traversal runner rejection, 4-way concurrent race against `trial_budget = 1` (`409 Conflict`),
//!       `setpgid`/`killpg` timeout reaping of background grandchildren, and `SKIPPED_CHEAP_KILL` audits.

use futures_util::{SinkExt, StreamExt};
use pyrite_core::config::PyriteConfig;
use pyrite_core::indicators::{IndicatorInstanceRequest, IndicatorRegistry};
use pyrite_core::vault::{OhlcvBar, Timeframe, VaultEngine};
use pyrite_server::db::{DrawingPoint, DrawingRecord, PyriteDb};
use pyrite_server::mcp::{handle_mcp_request, JsonRpcRequest};
use pyrite_server::replay::{ReplayServerMsg, ReplaySessionState};
use pyrite_server::{build_router, AppState};
use serde_json::json;
use std::path::PathBuf;
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;

/// Generate `n` deterministic synthetic daily OHLCV bars for unit-testing replay state transitions.
fn make_bars(n: usize) -> Vec<OhlcvBar> {
    (0..n)
        .map(|i| {
            let t = 1_577_836_800 + (i as i64) * 86400;
            let px = 100.0 + (i as f64) * 0.5;
            OhlcvBar {
                time: t,
                date_str: format!("2020-01-{:02}", (i % 28) + 1),
                open: px,
                high: px + 1.0,
                low: px - 0.5,
                close: px + 0.25,
                volume: 1000.0,
            }
        })
        .collect()
}

/// Verify SQLite persistence across database re-opens for interactive chart drawings,
/// saved workspace layouts, and cached strategy run summaries.
#[test]
fn test_sqlite_drawings_layouts_and_runs_persistence() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("state/pyrite.db");
    let db = PyriteDb::open(&db_path).unwrap();

    let rec = DrawingRecord {
        id: "drw_1".to_string(),
        vault_id: "multi_asset_etf_daily_20y_v1".to_string(),
        symbol: "SPY".to_string(),
        timeframe: "1d".to_string(),
        tool_type: "trendline".to_string(),
        points: vec![
            DrawingPoint {
                time: 1_500_000_000,
                price: 245.5,
            },
            DrawingPoint {
                time: 1_550_000_000,
                price: 289.0,
            },
        ],
        style: json!({ "color": "#f59e0b", "lineWidth": 2 }),
        created_at: String::new(),
        updated_at: String::new(),
    };

    db.upsert_drawing(rec).unwrap();

    // Reopen SQLite from disk to verify persistence across restarts
    let db2 = PyriteDb::open(&db_path).unwrap();
    let list = db2
        .list_drawings("multi_asset_etf_daily_20y_v1", "SPY", "1d")
        .unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].id, "drw_1");
    assert_eq!(list[0].points.len(), 2);

    assert!(db2.delete_drawing("drw_1").unwrap());
    assert!(db2
        .list_drawings("multi_asset_etf_daily_20y_v1", "SPY", "1d")
        .unwrap()
        .is_empty());

    // Layout persistence
    let layout = json!({ "vault_id": "multi_asset_etf_daily_20y_v1", "symbol": "SPY" });
    db2.save_layout("default", &layout).unwrap();
    assert_eq!(db2.get_layout("default").unwrap(), Some(layout));

    // Strategy run persistence
    db2.record_strategy_run(
        "run_1",
        "multi_asset_etf_daily_20y_v1",
        "SPY",
        "1d",
        "etf_vol_managed_corr_risk_parity",
        &json!({}),
        "FALSIFIED_IS",
        0.7309,
        0.9011,
        0.0429,
        0.0871,
        &json!({ "verdict": "FALSIFIED_IS" }),
    )
    .unwrap();
    let runs = db2
        .list_strategy_runs(Some("multi_asset_etf_daily_20y_v1"), 10)
        .unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].run_id, "run_1");
}

/// Verify in-memory `ReplaySessionState` never leaks bars beyond `cursor` on `snapshot`,
/// reveals strictly 1 bar per `step_forward`, and clamps future `seek_date` calls to the last IS bar.
#[test]
fn test_replay_state_machine_strict_causality() {
    let bars = make_bars(100);
    let ind_reg = IndicatorRegistry::with_defaults();
    let mut sess = ReplaySessionState::new(
        "test_vault".to_string(),
        "SPY".to_string(),
        "1d".to_string(),
        "2020-04-09".to_string(),
        bars.clone(),
        Some(50),
        None,
        vec![IndicatorInstanceRequest {
            instance_id: "r1".to_string(),
            indicator_id: "rsi".to_string(),
            params: json!({ "period": 14 }),
        }],
    );

    // Snapshot at cursor=50 must have exactly 51 bars (0..=50) and ZERO future bars
    match sess.snapshot(&ind_reg) {
        ReplayServerMsg::Snapshot {
            cursor,
            total_bars,
            bars: sent,
            ..
        } => {
            assert_eq!(cursor, 50);
            assert_eq!(total_bars, 100);
            assert_eq!(sent.len(), 51);
            assert_eq!(sent.last().unwrap().time, bars[50].time);
        }
        other => panic!("Expected Snapshot, got {other:?}"),
    }

    // Step +1 bar reveals ONLY bar 51
    match sess.step_forward(&ind_reg).unwrap() {
        ReplayServerMsg::BarTick { cursor, bar, .. } => {
            assert_eq!(cursor, 51);
            assert_eq!(bar.time, bars[51].time);
        }
        other => panic!("Expected BarTick, got {other:?}"),
    }

    // Seek far into the future clamps at last IS bar (index 99)
    match sess.seek_date("2099-12-31", &ind_reg) {
        ReplayServerMsg::Snapshot {
            cursor,
            bars: sent,
            ..
        } => {
            assert_eq!(cursor, 99);
            assert_eq!(sent.len(), 100);
        }
        other => panic!("Expected Snapshot, got {other:?}"),
    }
    assert!(sess.step_forward(&ind_reg).is_none());
}

/// Spin up a live Axum WebSocket listener on an ephemeral loopback port and verify causal
/// `init`, `step`, and post-IS `seek_date` clamping against real `SPY` daily vault bars.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_live_websocket_causal_replay_over_axum() {
    let tmp = TempDir::new().unwrap();
    let bab_root = std::env::var("PYRITE_BAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("mystuf/development/build-A-bot")
        });
    let vault_root = std::env::var("PYRITE_VAULT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/mnt/storage/mystuf/oos_vault/build-A-bot"));
    let cfg = PyriteConfig::for_testing(tmp.path().to_path_buf(), bab_root, vault_root);

    let state = AppState::from_config(cfg.clone()).unwrap();
    let expected_bars = VaultEngine::discover(&cfg)
        .unwrap()
        .load_bars("multi_asset_etf_daily_20y_v1", "SPY", Timeframe::D1, None, None, None)
        .unwrap();

    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let ws_url = format!("ws://{addr}/api/ws/replay");
    let (mut ws, _) = tokio_tungstenite::connect_async(&ws_url).await.unwrap();

    // 1. Init at cursor 120
    let init_cmd = json!({
        "type": "init",
        "vault_id": "multi_asset_etf_daily_20y_v1",
        "symbol": "SPY",
        "timeframe": "1d",
        "start_index": 120,
        "indicators": [{ "instance_id": "ind1", "indicator_id": "ema_ribbon", "params": { "count": 3 } }]
    });
    ws.send(Message::Text(init_cmd.to_string())).await.unwrap();

    let msg1 = ws.next().await.unwrap().unwrap();
    let parsed1: ReplayServerMsg = serde_json::from_str(&msg1.into_text().unwrap()).unwrap();
    match parsed1 {
        ReplayServerMsg::Snapshot {
            cursor,
            total_bars,
            is_cutoff,
            bars,
            indicators,
            ..
        } => {
            assert_eq!(cursor, 120);
            assert_eq!(total_bars, expected_bars.bars.len());
            assert_eq!(is_cutoff, "2020-07-14");
            assert_eq!(bars.len(), 121);
            assert_eq!(bars[120].time, expected_bars.bars[120].time);
            assert_eq!(indicators.len(), 1);
            assert_eq!(indicators[0].series[0].points.len(), 121);
        }
        other => panic!("Expected Snapshot, got {other:?}"),
    }

    // 2. Step +1 bar
    ws.send(Message::Text(json!({ "type": "step" }).to_string()))
        .await
        .unwrap();
    let msg2 = ws.next().await.unwrap().unwrap();
    let parsed2: ReplayServerMsg = serde_json::from_str(&msg2.into_text().unwrap()).unwrap();
    match parsed2 {
        ReplayServerMsg::BarTick { cursor, bar, .. } => {
            assert_eq!(cursor, 121);
            assert_eq!(bar.time, expected_bars.bars[121].time);
        }
        other => panic!("Expected BarTick, got {other:?}"),
    }

    // 3. Seek beyond IS cutoff (2025-01-01) must clamp at 2020-07-14
    ws.send(Message::Text(
        json!({ "type": "seek_date", "date": "2025-01-01" }).to_string(),
    ))
    .await
    .unwrap();
    let msg3 = ws.next().await.unwrap().unwrap();
    let parsed3: ReplayServerMsg = serde_json::from_str(&msg3.into_text().unwrap()).unwrap();
    match parsed3 {
        ReplayServerMsg::Snapshot {
            cursor,
            total_bars,
            bars,
            ..
        } => {
            assert_eq!(cursor, total_bars - 1);
            assert!(bars.last().unwrap().time <= expected_bars.is_cutoff_sec);
        }
        other => panic!("Expected Snapshot, got {other:?}"),
    }

    let _ = ws.close(None).await;
    srv.abort();
}

/// Exercise Pyrite's JSON-RPC 2.0 MCP server end-to-end: list all 18 tools, save and run a
/// custom DSL strategy, fetch worst drawdowns, run `investigate_drop_news` on the `2020-03-16`
/// COVID Fed shock (verifying SQLite chart note pinning), and confirm OOS dates are blocked.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_mcp_protocol_dsl_external_experiment_and_drop_investigation() {
    let tmp = TempDir::new().unwrap();
    let bab_root = std::env::var("PYRITE_BAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("mystuf/development/build-A-bot")
        });
    let vault_root = std::env::var("PYRITE_VAULT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/mnt/storage/mystuf/oos_vault/build-A-bot"));
    let cfg = PyriteConfig::for_testing(tmp.path().to_path_buf(), bab_root, vault_root);
    let state = AppState::from_config(cfg).unwrap();

    // 1. MCP initialize & tools/list
    let init_resp = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(1)),
            method: "initialize".to_string(),
            params: json!({}),
        },
    )
    .await
    .unwrap();
    assert!(init_resp.error.is_none());
    assert_eq!(init_resp.result.unwrap()["serverInfo"]["name"], "pyrite-mcp");

    let list_resp = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(2)),
            method: "tools/list".to_string(),
            params: json!({}),
        },
    )
    .await
    .unwrap();
    let tools = list_resp.result.unwrap()["tools"].as_array().unwrap().clone();
    assert_eq!(tools.len(), 18);

    // 2. Create custom DSL strategy via MCP
    let create_resp = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(3)),
            method: "tools/call".to_string(),
            params: json!({
                "name": "create_dsl_strategy",
                "arguments": {
                    "spec": {
                        "id": "mcp_test_ema",
                        "name": "MCP Test EMA",
                        "description": "Created over MCP",
                        "allow_short": false,
                        "position_size": 1.0,
                        "atr_period": 14,
                        "atr_stop_mult": 2.5,
                        "slippage_bps": 3.0,
                        "commission_bps": 1.0,
                        "indicators": [
                            { "alias": "fast", "indicator_id": "talib_ema", "params": { "timeperiod": 10 }, "series_index": 0 },
                            { "alias": "slow", "indicator_id": "talib_ema", "params": { "timeperiod": 30 }, "series_index": 0 }
                        ],
                        "entry_long": [
                            { "left": { "kind": "indicator", "alias": "fast" }, "op": "crosses_above", "right": { "kind": "indicator", "alias": "slow" } }
                        ],
                        "exit_long": [
                            { "left": { "kind": "indicator", "alias": "fast" }, "op": "crosses_below", "right": { "kind": "indicator", "alias": "slow" } }
                        ]
                    }
                }
            }),
        },
    )
    .await
    .unwrap();
    let created = create_resp.result.unwrap()["structuredContent"].clone();
    assert_eq!(created["saved"], true);
    let saved_id = created["strategy"]["id"].as_str().unwrap().to_string();

    // 3. Run falsification on newly created DSL strategy via MCP
    let run_resp = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(4)),
            method: "tools/call".to_string(),
            params: json!({
                "name": "run_falsification",
                "arguments": {
                    "vault_id": "multi_asset_etf_daily_20y_v1",
                    "symbol": "SPY",
                    "timeframe": "1d",
                    "strategy_id": saved_id,
                    "n_folds": 4
                }
            }),
        },
    )
    .await
    .unwrap();
    let run_sc = run_resp.result.unwrap()["structuredContent"].clone();
    let run_id = run_sc["run_id"].as_str().unwrap().to_string();
    assert!(!run_sc["drawdown_events"].as_array().unwrap().is_empty());

    // 4. Query drawdown events via MCP
    let dd_resp = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(5)),
            method: "tools/call".to_string(),
            params: json!({
                "name": "get_drawdown_events",
                "arguments": { "run_id": run_id }
            }),
        },
    )
    .await
    .unwrap();
    assert!(!dd_resp.result.unwrap()["structuredContent"]["drawdown_events"]
        .as_array()
        .unwrap()
        .is_empty());

    // 5. Investigate a known macro shock day (2020-03-16 COVID Fed cut) & verify OOS rejection
    let inv_resp = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(6)),
            method: "tools/call".to_string(),
            params: json!({
                "name": "investigate_drop_news",
                "arguments": {
                    "vault_id": "multi_asset_etf_daily_20y_v1",
                    "symbol": "SPY",
                    "timeframe": "1d",
                    "date": "2020-03-16",
                    "auto_pin_note": true
                }
            }),
        },
    )
    .await
    .unwrap();
    let inv_sc = inv_resp.result.unwrap()["structuredContent"].clone();
    assert!(!inv_sc["macro_events"].as_array().unwrap().is_empty());
    assert!(inv_sc["pinned_drawing_id"].as_str().is_some());

    // Verify note actually persisted in SQLite drawings for SPY 1d
    let drawings = state
        .db
        .list_drawings("multi_asset_etf_daily_20y_v1", "SPY", "1d")
        .unwrap();
    assert_eq!(drawings.len(), 1);
    assert_eq!(drawings[0].tool_type, "note");

    // Verify OOS date investigation is strictly blocked
    let oos_inv = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(7)),
            method: "tools/call".to_string(),
            params: json!({
                "name": "investigate_drop_news",
                "arguments": {
                    "vault_id": "multi_asset_etf_daily_20y_v1",
                    "symbol": "SPY",
                    "date": "2023-03-10"
                }
            }),
        },
    )
    .await
    .unwrap();
    assert_eq!(oos_inv.result.unwrap()["isError"], true);
}

/// Verify Phase 2 end-to-end over MCP using pure-POSIX shell CLI fixtures (zero Python dependency):
/// 1. Legacy `build-A-bot` baseline selection trials (`6` on `multi_asset_etf_daily_20y_v1`) import on startup.
/// 2. Clean causal runner passes both `60%` and `80%` canary probes (`max_abs_diff == 0.0`) and enriches SHAP drivers.
/// 3. Leaky runner is caught and killed (`FAILED_LEAKAGE`, `max_abs_diff >= 0.34`).
/// 4. Unified DSR `N` increments `6 -> 8`, hypothesis transitions to `EXHAUSTED` (`2/2`), and trial #3 is rejected.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_phase2_hypotheses_unified_dsr_and_truncated_prefix_canary() {
    use pyrite_core::falsification::canary::write_weights_parquet;
    use pyrite_core::falsification::runner::{ExternalSignalPoint, FeatureDriver};
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    let bab_root = std::env::var("PYRITE_BAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("mystuf/development/build-A-bot")
        });
    let vault_root = std::env::var("PYRITE_VAULT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/mnt/storage/mystuf/oos_vault/build-A-bot"));
    let cfg = PyriteConfig::for_testing(tmp.path().to_path_buf(), bab_root, vault_root);
    let state = AppState::from_config(cfg).unwrap();

    // 1. Verify P4=Option A legacy build-A-bot DSR trial import (6 baseline trials on multi_asset_etf_daily_20y_v1)
    let init_srs = state
        .db
        .list_vault_selection_srs("multi_asset_etf_daily_20y_v1")
        .unwrap();
    assert_eq!(
        init_srs.len(),
        6,
        "Expected 6 imported legacy baseline trials on multi_asset_etf_daily_20y_v1"
    );

    // 2. Open hypothesis with tight budget = 2 via MCP
    let open_resp = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(10)),
            method: "tools/call".to_string(),
            params: json!({
                "name": "open_hypothesis",
                "arguments": {
                    "hypothesis_id": "hyp_canary_test",
                    "title": "Canary & Budget Test Thesis",
                    "thesis": "Verify strict trial budget cap and 2-probe Truncated-Prefix Canary.",
                    "vault_id": "multi_asset_etf_daily_20y_v1",
                    "symbol": "SPY",
                    "trial_budget": 2
                }
            }),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        open_resp.result.unwrap()["structuredContent"]["status"],
        "OPEN"
    );

    // 3. Prepare pure-POSIX shell CLI fixtures copying prebuilt clean vs leaky weights Parquet (zero Python in cargo test!)
    let spy = state
        .vaults
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::D1,
            None,
            None,
            None,
        )
        .unwrap();
    let full_signals: Vec<ExternalSignalPoint> = spy
        .bars
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let w = if (i / 40) % 2 == 0 { 0.8 } else { 0.2 };
            ExternalSignalPoint {
                time: b.time,
                weight: w,
                fold_id: Some((i / 500) as i32),
                raw_prob: Some(0.45 + 0.2 * w),
                confidence: Some(0.45 + 0.2 * w),
                top_drivers: vec![
                    FeatureDriver {
                        feature: "rsi_14".to_string(),
                        contribution: 0.18,
                    },
                    FeatureDriver {
                        feature: "natr_14".to_string(),
                        contribution: -0.09,
                    },
                ],
            }
        })
        .collect();
    let mut leaky_signals = full_signals.clone();
    leaky_signals[500].weight += 0.35; // Deliberate lookahead drift!

    let full_pq = tmp.path().join("fixture_full.parquet");
    let leaky_pq = tmp.path().join("fixture_leaky_probe.parquet");
    write_weights_parquet(&full_pq, &full_signals).unwrap();
    write_weights_parquet(&leaky_pq, &leaky_signals).unwrap();

    let make_runner_script = |name: &str, probe_src: &std::path::Path| -> PathBuf {
        let script_path = tmp.path().join(name);
        let body = format!(
            "#!/bin/sh\nOUT=\"\"\nMODE=\"full_is\"\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in\n    --out) OUT=\"$2\"; shift 2 ;;\n    --mode) MODE=\"$2\"; shift 2 ;;\n    *) shift ;;\n  esac\ndone\nif [ \"$MODE\" = \"canary_probe\" ]; then\n  cp \"{}\" \"$OUT\"\nelse\n  cp \"{}\" \"$OUT\"\nfi\n",
            probe_src.display(),
            full_pq.display(),
        );
        std::fs::write(&script_path, body).unwrap();
        let mut perms = std::fs::metadata(&script_path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).unwrap();
        script_path
    };

    let clean_sh = make_runner_script("clean_runner.sh", &full_pq);
    let leaky_sh = make_runner_script("leaky_runner.sh", &leaky_pq);

    for (rid, path) in [("clean_cli", &clean_sh), ("leaky_cli", &leaky_sh)] {
        let reg = handle_mcp_request(
            &state,
            JsonRpcRequest {
                jsonrpc: Some("2.0".to_string()),
                id: Some(json!(11)),
                method: "tools/call".to_string(),
                params: json!({
                    "name": "register_external_runner",
                    "arguments": {
                        "runner_id": rid,
                        "name": rid,
                        "executable": path.display().to_string(),
                        "fixed_args": [],
                        "working_dir": tmp.path().display().to_string(),
                        "default_seed": 42,
                        "timeout_secs": 30
                    }
                }),
            },
        )
        .await
        .unwrap();
        assert_eq!(reg.result.unwrap()["isError"], false);
    }

    // 4. Trial #1 (Clean CLI with force_canary=true) -> Canary MUST PASS (max_abs_diff == 0.0) & enrich drivers!
    let r1 = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(12)),
            method: "tools/call".to_string(),
            params: json!({
                "name": "run_external_runner",
                "arguments": {
                    "title": "Clean Causal Runner",
                    "runner_id": "clean_cli",
                    "vault_id": "multi_asset_etf_daily_20y_v1",
                    "symbol": "SPY",
                    "hypothesis_id": "hyp_canary_test",
                    "force_canary": true
                }
            }),
        },
    )
    .await
    .unwrap();
    let sc1 = r1.result.unwrap()["structuredContent"].clone();
    assert_eq!(sc1["canary_audit"]["status"], "PASSED");
    assert_eq!(sc1["canary_audit"]["passed"], true);
    assert!(sc1["canary_audit"]["max_abs_diff"].as_f64().unwrap() <= 1e-12);
    assert!(!sc1["drawdown_events"][0]["worst_bar_drivers"]
        .as_array()
        .unwrap()
        .is_empty());

    // 5. Trial #2 (Leaky CLI with force_canary=true) -> Canary MUST CATCH & KILL leakage!
    let r2 = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(13)),
            method: "tools/call".to_string(),
            params: json!({
                "name": "run_external_runner",
                "arguments": {
                    "title": "Leaky Lookahead Runner",
                    "runner_id": "leaky_cli",
                    "vault_id": "multi_asset_etf_daily_20y_v1",
                    "symbol": "SPY",
                    "hypothesis_id": "hyp_canary_test",
                    "force_canary": true
                }
            }),
        },
    )
    .await
    .unwrap();
    let sc2 = r2.result.unwrap()["structuredContent"].clone();
    assert_eq!(sc2["canary_audit"]["status"], "FAILED_LEAKAGE");
    assert_eq!(sc2["canary_audit"]["passed"], false);
    assert!(sc2["canary_audit"]["max_abs_diff"].as_f64().unwrap() >= 0.34);

    // 6. Verify unified DSR ledger incremented from 6 -> 8 AND hypothesis is now EXHAUSTED (2/2)!
    let after_srs = state
        .db
        .list_vault_selection_srs("multi_asset_etf_daily_20y_v1")
        .unwrap();
    assert_eq!(after_srs.len(), 8);
    let hyp = state.db.get_hypothesis("hyp_canary_test").unwrap().unwrap();
    assert_eq!(hyp.trials_used, 2);
    assert_eq!(hyp.status, "EXHAUSTED");

    // 7. Trial #3 against EXHAUSTED hypothesis MUST be blocked!
    let r3 = handle_mcp_request(
        &state,
        JsonRpcRequest {
            jsonrpc: Some("2.0".to_string()),
            id: Some(json!(14)),
            method: "tools/call".to_string(),
            params: json!({
                "name": "run_external_runner",
                "arguments": {
                    "title": "Over Budget Trial",
                    "runner_id": "clean_cli",
                    "vault_id": "multi_asset_etf_daily_20y_v1",
                    "symbol": "SPY",
                    "hypothesis_id": "hyp_canary_test",
                    "force_canary": true
                }
            }),
        },
    )
    .await
    .unwrap();
    assert_eq!(r3.result.unwrap()["isError"], true);
}

/// Adversarial security, concurrency, and process-group regression test (`B1`, `W2`, `W3`, `W5`, `W6`):
/// 1. Rejects cross-origin `Origin` and `Sec-Fetch-Site: cross-site` POSTs with `403 Forbidden`,
///    and blocks `/bin/sh -c` and `../` runner IDs with `400 Bad Request`.
/// 2. Fires 4 concurrent falsification runs against `trial_budget = 1` and asserts `1` `200 OK`
///    winner + `3` `409 Conflict` losers (`trials_used == 1`, zero TOCTOU overshoot).
/// 3. Confirms a timed-out runner kills its background grandchild via `setpgid`/`killpg` and spends its budget slot.
/// 4. Confirms exit-0 missing `--out` errors cleanly and `SKIPPED_CHEAP_KILL` writes empty probes to SQLite.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_adversarial_b1_w2_w3_w5_security_concurrency_and_process_group() {
    use pyrite_core::falsification::canary::write_weights_parquet;
    use pyrite_core::falsification::runner::ExternalSignalPoint;
    use reqwest::StatusCode;
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    let bab_root = std::env::var("PYRITE_BAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("mystuf/development/build-A-bot")
        });
    let vault_root = std::env::var("PYRITE_VAULT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/mnt/storage/mystuf/oos_vault/build-A-bot"));
    let cfg = PyriteConfig::for_testing(tmp.path().to_path_buf(), bab_root, vault_root);
    let state = AppState::from_config(cfg).unwrap();

    let app = build_router(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = reqwest::Client::new();

    // =========================================================================
    // 1. B1 & W6: Cross-Origin CSRF Rejection + Shell / Traversal Runner Blocks
    // =========================================================================
    let resp_evil_origin = client
        .post(format!("{base_url}/api/runners"))
        .header("Origin", "https://evil.example")
        .header("Content-Type", "application/json")
        .body(r#"{"runner_id":"x","name":"x","executable":"/bin/true"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp_evil_origin.status(), StatusCode::FORBIDDEN);

    let resp_cross_site = client
        .post(format!("{base_url}/api/runners"))
        .header("Sec-Fetch-Site", "cross-site")
        .header("Content-Type", "application/json")
        .body(r#"{"runner_id":"x","name":"x","executable":"/bin/true"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp_cross_site.status(), StatusCode::FORBIDDEN);

    let resp_evil_mcp = client
        .post(format!("{base_url}/mcp"))
        .header("Origin", "http://attacker.example:8000")
        .header("Content-Type", "application/json")
        .body(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp_evil_mcp.status(), StatusCode::FORBIDDEN);

    // Same-origin loopback allowed through guard, then rejected by runner binary/flag sandbox!
    let resp_shell_rce = client
        .post(format!("{base_url}/api/runners"))
        .header("Origin", "http://127.0.0.1:8788")
        .header("Content-Type", "application/json")
        .body(
            json!({
                "runner_id": "bad_shell",
                "name": "Shell RCE Attempt",
                "executable": "/bin/sh",
                "fixed_args": ["-c", "echo pwned"],
                "working_dir": tmp.path().display().to_string()
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(resp_shell_rce.status(), StatusCode::BAD_REQUEST);

    let resp_traversal_id = client
        .post(format!("{base_url}/api/runners"))
        .header("Content-Type", "application/json")
        .body(
            json!({
                "runner_id": "../escape_dir",
                "name": "Path Traversal ID",
                "executable": "/usr/bin/python3",
                "fixed_args": ["script.py"],
                "working_dir": tmp.path().display().to_string()
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(resp_traversal_id.status(), StatusCode::BAD_REQUEST);

    // =========================================================================
    // 2. W2: Concurrent Budget Race Against `trial_budget = 1` + HTTP 409 Conflict
    // =========================================================================
    let open_race = client
        .post(format!("{base_url}/api/hypotheses"))
        .header("Content-Type", "application/json")
        .body(
            json!({
                "hypothesis_id": "hyp_race_budget_1",
                "title": "Single Slot Concurrency Test",
                "thesis": "Only one of four parallel requests may win the budget=1 slot.",
                "vault_id": "multi_asset_etf_daily_20y_v1",
                "symbol": "SPY",
                "trial_budget": 1
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(open_race.status(), StatusCode::OK);

    let race_futs = (0..4).map(|_| {
        let c = client.clone();
        let url = format!("{base_url}/api/falsification/run");
        async move {
            c.post(url)
                .header("Content-Type", "application/json")
                .body(
                    json!({
                        "vault_id": "multi_asset_etf_daily_20y_v1",
                        "symbol": "SPY",
                        "timeframe": "1d",
                        "strategy_id": "sma_crossover",
                        "params": {},
                        "hypothesis_id": "hyp_race_budget_1"
                    })
                    .to_string(),
                )
                .send()
                .await
                .unwrap()
                .status()
        }
    });
    let statuses = futures_util::future::join_all(race_futs).await;
    let ok_count = statuses.iter().filter(|&&s| s == StatusCode::OK).count();
    let conflict_count = statuses
        .iter()
        .filter(|&&s| s == StatusCode::CONFLICT)
        .count();
    assert_eq!(
        (ok_count, conflict_count),
        (1, 3),
        "Expected 1 winner (200 OK) and 3 losers (409 Conflict), got {statuses:?}"
    );
    let race_hyp = state
        .db
        .get_hypothesis("hyp_race_budget_1")
        .unwrap()
        .unwrap();
    assert_eq!(race_hyp.trials_used, 1);
    assert_eq!(race_hyp.status, "EXHAUSTED");

    // =========================================================================
    // 3. W3 & W5: Runner Timeout + Process-Group Grandchild Kill + Spent Slot
    // =========================================================================
    let gpid_file = tmp.path().join("grandchild.pid");
    let timeout_sh = tmp.path().join("timeout_grandchild_runner.sh");
    std::fs::write(
        &timeout_sh,
        format!(
            "#!/bin/sh\nsleep 30 &\necho $! > \"{}\"\nsleep 10\n",
            gpid_file.display()
        ),
    )
    .unwrap();
    let mut p_to = std::fs::metadata(&timeout_sh).unwrap().permissions();
    p_to.set_mode(0o755);
    std::fs::set_permissions(&timeout_sh, p_to).unwrap();

    let reg_to = client
        .post(format!("{base_url}/api/runners"))
        .header("Content-Type", "application/json")
        .body(
            json!({
                "runner_id": "timeout_pg_runner",
                "name": "Timeout Process Group Test",
                "executable": timeout_sh.display().to_string(),
                "fixed_args": [],
                "working_dir": tmp.path().display().to_string(),
                "default_seed": 42,
                "timeout_secs": 1
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(reg_to.status(), StatusCode::OK);

    client
        .post(format!("{base_url}/api/hypotheses"))
        .header("Content-Type", "application/json")
        .body(
            json!({
                "hypothesis_id": "hyp_timeout_1",
                "title": "Timeout Spend Test",
                "thesis": "Timed-out subprocess must spend its pre-reserved budget slot.",
                "vault_id": "multi_asset_etf_daily_20y_v1",
                "symbol": "SPY",
                "trial_budget": 1
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();

    let exec_to = client
        .post(format!("{base_url}/api/experiments/run-external"))
        .header("Content-Type", "application/json")
        .body(
            json!({
                "title": "Should Timeout & Kill Grandchild",
                "runner_id": "timeout_pg_runner",
                "vault_id": "multi_asset_etf_daily_20y_v1",
                "symbol": "SPY",
                "hypothesis_id": "hyp_timeout_1",
                "force_canary": false
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(exec_to.status(), StatusCode::BAD_REQUEST);
    let to_body = exec_to.text().await.unwrap();
    assert!(
        to_body.contains("timed out"),
        "Expected timeout message, got {to_body}"
    );

    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let gpid: i32 = std::fs::read_to_string(&gpid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let alive = unsafe { libc::kill(gpid, 0) == 0 };
    assert!(
        !alive,
        "Grandchild PID {gpid} survived runner timeout — setpgid/killpg failed!"
    );

    let to_hyp = state.db.get_hypothesis("hyp_timeout_1").unwrap().unwrap();
    assert_eq!(to_hyp.trials_used, 1);
    assert_eq!(to_hyp.status, "EXHAUSTED");

    // =========================================================================
    // 4. Exit-0 Missing Output Parquet + SKIPPED_CHEAP_KILL Empty-Probes DB Write
    // =========================================================================
    let noop_sh = tmp.path().join("noop_runner.sh");
    std::fs::write(&noop_sh, "#!/bin/sh\nexit 0\n").unwrap();
    let mut p_noop = std::fs::metadata(&noop_sh).unwrap().permissions();
    p_noop.set_mode(0o755);
    std::fs::set_permissions(&noop_sh, p_noop).unwrap();

    client
        .post(format!("{base_url}/api/runners"))
        .header("Content-Type", "application/json")
        .body(
            json!({
                "runner_id": "noop_exit0",
                "name": "Noop Exit 0",
                "executable": noop_sh.display().to_string(),
                "working_dir": tmp.path().display().to_string(),
                "timeout_secs": 10
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();

    let exec_noop = client
        .post(format!("{base_url}/api/experiments/run-external"))
        .header("Content-Type", "application/json")
        .body(
            json!({
                "title": "Exit 0 Missing Out",
                "runner_id": "noop_exit0",
                "vault_id": "multi_asset_etf_daily_20y_v1",
                "symbol": "SPY"
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(exec_noop.status(), StatusCode::BAD_REQUEST);
    let noop_body = exec_noop.text().await.unwrap();
    assert!(noop_body.contains("did not write expected output Parquet"));

    // Flat-zero weights with force_canary=false -> exercises SKIPPED_CHEAP_KILL + empty probes DB write
    let spy = state
        .vaults
        .load_bars(
            "multi_asset_etf_daily_20y_v1",
            "SPY",
            Timeframe::D1,
            None,
            None,
            None,
        )
        .unwrap();
    let flat_signals: Vec<ExternalSignalPoint> = spy
        .bars
        .iter()
        .map(|b| ExternalSignalPoint {
            time: b.time,
            weight: 0.0,
            fold_id: Some(0),
            raw_prob: Some(0.5),
            confidence: Some(0.0),
            top_drivers: Vec::new(),
        })
        .collect();
    let flat_pq = tmp.path().join("flat_zero.parquet");
    write_weights_parquet(&flat_pq, &flat_signals).unwrap();

    let flat_sh = tmp.path().join("flat_runner.sh");
    std::fs::write(
        &flat_sh,
        format!(
            "#!/bin/sh\nOUT=\"\"\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in\n    --out) OUT=\"$2\"; shift 2 ;;\n    *) shift ;;\n  esac\ndone\ncp \"{}\" \"$OUT\"\n",
            flat_pq.display()
        ),
    )
    .unwrap();
    let mut p_flat = std::fs::metadata(&flat_sh).unwrap().permissions();
    p_flat.set_mode(0o755);
    std::fs::set_permissions(&flat_sh, p_flat).unwrap();

    client
        .post(format!("{base_url}/api/runners"))
        .header("Content-Type", "application/json")
        .body(
            json!({
                "runner_id": "flat_cheap_kill",
                "name": "Flat Cheap Kill",
                "executable": flat_sh.display().to_string(),
                "working_dir": tmp.path().display().to_string(),
                "timeout_secs": 15
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();

    let exec_flat = client
        .post(format!("{base_url}/api/experiments/run-external"))
        .header("Content-Type", "application/json")
        .body(
            json!({
                "title": "Flat Zero Weights Gate-First Skip",
                "runner_id": "flat_cheap_kill",
                "vault_id": "multi_asset_etf_daily_20y_v1",
                "symbol": "SPY",
                "force_canary": false
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(exec_flat.status(), StatusCode::OK);
    let flat_text = exec_flat.text().await.unwrap();
    let flat_json: serde_json::Value = serde_json::from_str(&flat_text).unwrap();
    assert_eq!(flat_json["canary_audit"]["status"], "SKIPPED_CHEAP_KILL");
    assert!(flat_json["canary_audit"]["probes"]
        .as_array()
        .unwrap()
        .is_empty());

    srv.abort();
}
