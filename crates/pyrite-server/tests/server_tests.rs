use futures_util::{SinkExt, StreamExt};
use pyrite_core::config::PyriteConfig;
use pyrite_core::indicators::{IndicatorInstanceRequest, IndicatorRegistry};
use pyrite_core::vault::{OhlcvBar, Timeframe, VaultEngine};
use pyrite_server::db::{DrawingPoint, DrawingRecord, PyriteDb};
use pyrite_server::replay::{ReplayServerMsg, ReplaySessionState};
use pyrite_server::{build_router, AppState};
use serde_json::json;
use std::path::PathBuf;
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;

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
