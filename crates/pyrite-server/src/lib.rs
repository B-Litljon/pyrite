pub mod db;
pub mod mcp;
pub mod news;
pub mod replay;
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

    if frontend_dist.is_dir() && index_html.is_file() {
        let serve = ServeDir::new(frontend_dist).not_found_service(ServeFile::new(index_html));
        app = app.fallback_service(serve);
    }

    app
}

fn is_loopback_http_origin(origin: &str) -> bool {
    let Some(rest) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    if let Some(v6) = host_port.strip_prefix('[') {
        return v6.starts_with("::1]") && (v6.len() == 4 || v6[4..].starts_with(':'));
    }
    let host = host_port.split(':').next().unwrap_or("");
    matches!(host, "127.0.0.1" | "localhost")
}

/// Reject browser cross-origin drive-by requests (`Sec-Fetch-Site: cross-site` or non-loopback `Origin`)
/// while allowing local CLI / MCP requests that omit browser `Origin` headers (B1).
async fn loopback_origin_guard(req: Request, next: Next) -> impl IntoResponse {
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

async fn run_custom_strategy_handler(
    State(state): State<AppState>,
    Json(mut payload): Json<RunCustomStrategyPayload>,
) -> impl IntoResponse {
    payload.spec.id = sanitize_dsl_id(&payload.spec.id);
    if let Err(e) = validate_dsl_spec(&payload.spec, &state.indicators) {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response();
    }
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

async fn run_falsification_handler(
    State(state): State<AppState>,
    Json(req): Json<FalsificationRunRequest>,
) -> impl IntoResponse {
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

async fn submit_external_experiment_handler(
    State(state): State<AppState>,
    Json(req): Json<ExternalExperimentRequest>,
) -> impl IntoResponse {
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

#[derive(Deserialize)]
struct HypothesesQuery {
    #[serde(default)]
    vault_id: Option<String>,
}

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

async fn open_hypothesis_handler(
    State(state): State<AppState>,
    Json(req): Json<OpenHypothesisRequest>,
) -> impl IntoResponse {
    match state.db.open_hypothesis(req) {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

#[derive(Deserialize)]
struct CloseHypothesisPayload {
    #[serde(default = "default_close_status")]
    status: String,
}

fn default_close_status() -> String {
    "ARCHIVED".to_string()
}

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

async fn investigate_drop_handler(
    State(state): State<AppState>,
    Json(req): Json<DropInvestigationRequest>,
) -> impl IntoResponse {
    match investigate_drop(&state.vaults, &state.indicators, &state.db, &req).await {
        Ok(report) => Json(report).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() }))).into_response(),
    }
}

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

async fn mcp_http_handler(
    State(state): State<AppState>,
    Json(req): Json<JsonRpcRequest>,
) -> impl IntoResponse {
    match handle_mcp_request(&state, req).await {
        Some(resp) => (StatusCode::OK, Json(resp)).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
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
