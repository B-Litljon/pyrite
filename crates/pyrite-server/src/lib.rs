pub mod db;
pub mod replay;

use axum::{
    extract::{Path as AxumPath, Query, State, WebSocketUpgrade},
    http::StatusCode,
    response::IntoResponse,
    routing::{delete, get, post},
    Json, Router,
};
use db::{DrawingRecord, PyriteDb};
use pyrite_core::artifacts::{list_artifacts, load_artifact};
use pyrite_core::blinding::count_oos_audit_entries;
use pyrite_core::config::PyriteConfig;
use pyrite_core::falsification::runner::{run_falsification_suite, FalsificationRunRequest};
use pyrite_core::falsification::strategies::StrategyRegistry;
use pyrite_core::indicators::{IndicatorInstanceRequest, IndicatorRegistry};
use pyrite_core::vault::{Timeframe, VaultEngine};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<PyriteConfig>,
    pub vaults: Arc<VaultEngine>,
    pub indicators: Arc<IndicatorRegistry>,
    pub strategies: Arc<StrategyRegistry>,
    pub db: PyriteDb,
}

impl AppState {
    pub fn from_config(config: PyriteConfig) -> anyhow::Result<Self> {
        let vaults = VaultEngine::discover(&config)?;
        let db = PyriteDb::open(&config.db_path)?;
        Ok(Self {
            config: Arc::new(config),
            vaults: Arc::new(vaults),
            indicators: Arc::new(IndicatorRegistry::with_defaults()),
            strategies: Arc::new(StrategyRegistry::with_defaults()),
            db,
        })
    }
}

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
        .route("/falsification/run", post(run_falsification_handler))
        .route("/falsification/runs", get(list_runs_handler))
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

    let mut app = Router::new()
        .nest("/api", api)
        .with_state(state)
        .layer(CorsLayer::permissive());

    if frontend_dist.is_dir() && index_html.is_file() {
        let serve = ServeDir::new(frontend_dist).not_found_service(ServeFile::new(index_html));
        app = app.fallback_service(serve);
    }

    app
}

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

async fn list_vaults_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.vaults.list_vaults())
}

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

fn default_tf() -> String {
    "1d".to_string()
}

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

async fn indicator_catalog_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.indicators.catalog())
}

#[derive(Deserialize)]
struct IndicatorComputePayload {
    vault_id: String,
    symbol: String,
    #[serde(default = "default_tf")]
    timeframe: String,
    instances: Vec<IndicatorInstanceRequest>,
}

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

async fn strategy_catalog_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.strategies.catalog())
}

async fn run_falsification_handler(
    State(state): State<AppState>,
    Json(req): Json<FalsificationRunRequest>,
) -> impl IntoResponse {
    let vaults = state.vaults.clone();
    let strats = state.strategies.clone();
    let vault_root = state.config.vault_root.clone();
    let db = state.db.clone();

    let res = tokio::task::spawn_blocking(move || {
        let run = run_falsification_suite(&vaults, &strats, &vault_root, &req)?;
        let summary_val = serde_json::to_value(&run.scorecard)?;
        let _ = db.record_strategy_run(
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
        );
        Ok::<_, anyhow::Error>(run)
    })
    .await;

    match res {
        Ok(Ok(run)) => Json(run).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

#[derive(Deserialize)]
struct RunsQuery {
    #[serde(default)]
    vault_id: Option<String>,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    25
}

async fn list_runs_handler(
    State(state): State<AppState>,
    Query(q): Query<RunsQuery>,
) -> impl IntoResponse {
    match state.db.list_strategy_runs(q.vault_id.as_deref(), q.limit.min(100)) {
        Ok(rows) => Json(rows).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

async fn list_artifacts_handler(State(state): State<AppState>) -> impl IntoResponse {
    let cfg = state.config.clone();
    match tokio::task::spawn_blocking(move || list_artifacts(&cfg)).await {
        Ok(list) => Json(list).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

#[derive(Deserialize)]
struct LoadArtifactQuery {
    id: String,
}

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

#[derive(Deserialize)]
struct DrawingsScopeQuery {
    vault_id: String,
    symbol: String,
    timeframe: String,
}

async fn list_drawings_handler(
    State(state): State<AppState>,
    Query(q): Query<DrawingsScopeQuery>,
) -> impl IntoResponse {
    match state.db.list_drawings(&q.vault_id, &q.symbol, &q.timeframe) {
        Ok(rows) => Json(rows).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

async fn upsert_drawing_handler(
    State(state): State<AppState>,
    Json(drawing): Json<DrawingRecord>,
) -> impl IntoResponse {
    match state.db.upsert_drawing(drawing) {
        Ok(saved) => Json(saved).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

async fn delete_drawing_handler(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> impl IntoResponse {
    match state.db.delete_drawing(&id) {
        Ok(deleted) => Json(json!({ "deleted": deleted, "id": id })).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

async fn clear_drawings_handler(
    State(state): State<AppState>,
    Query(q): Query<DrawingsScopeQuery>,
) -> impl IntoResponse {
    match state.db.clear_drawings(&q.vault_id, &q.symbol, &q.timeframe) {
        Ok(count) => Json(json!({ "deleted_count": count })).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

#[derive(Deserialize)]
struct LayoutQuery {
    #[serde(default = "default_layout_key")]
    key: String,
}

fn default_layout_key() -> String {
    "default".to_string()
}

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

async fn ws_replay_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    let vaults = state.vaults.clone();
    let inds = state.indicators.clone();
    ws.on_upgrade(move |socket| replay::handle_replay_socket(socket, vaults, inds))
}
