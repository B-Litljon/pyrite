use crate::falsification::canary::{load_weights_parquet, CanaryAuditReport};
use crate::falsification::drawdowns::{detect_drawdown_events, DrawdownEvent};
use crate::falsification::stats::{
    calendar_regime_concentration, compute_matrix_pbo, deflated_sharpe_ratio, effective_var_sr,
    hlz_haircut_sharpe, sample_moments_biased,
};
use crate::falsification::strategies::{
    FrictionConfig, KillCriteriaConfig, Strategy, StrategyRegistry, StrategyScope, StrategySpecMeta,
};
use crate::falsification::walk_forward::{
    evaluate_regime_blocks, evaluate_walk_forward_folds, RegimeBlock, WalkForwardFold,
};
use crate::vault::{infer_periods_per_year, OhlcvBar, Timeframe, VaultEngine, VaultPanel};
use anyhow::{anyhow, Result};
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeValuePoint {
    pub time: i64,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeMarker {
    pub time: i64,
    pub position: String, // "belowBar" | "aboveBar"
    pub color: String,
    pub shape: String, // "arrowUp" | "arrowDown" | "circle"
    pub text: String,
    pub side: String, // "BUY" | "SELL" | "TRIM" | "SHORT" | "EXIT"
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KillGateCheck {
    pub gate_id: String,
    pub label: String,
    pub observed: f64,
    pub threshold: f64,
    pub comparator: String, // ">=" | "<=" | ">"
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KillGateScorecard {
    pub verdict: String, // "SURVIVED_IS_GATES" | "FALSIFIED_IS"
    pub passed_gates: usize,
    pub total_gates: usize,
    pub n_obs: usize,
    pub periods_per_year: f64,
    pub sr_per_obs: f64,
    pub sr_annualized: f64,
    pub skew: f64,
    pub kurt: f64,
    pub total_return: f64,
    pub max_drawdown: f64,
    pub trade_count: usize,
    pub mean_turnover: f64,
    pub max_regime_concentration: f64,
    pub min_2x_friction_sharpe_ann: f64,
    pub median_perturbation_sharpe_ann: f64,
    pub dsr: f64,
    pub dsr_n_trials: usize,
    pub pbo: f64,
    pub hlz_haircut_sr: f64,
    pub causality_prefix_max_diff: f64,
    pub gates: Vec<KillGateCheck>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FalsificationRunRequest {
    pub vault_id: String,
    pub symbol: String,
    #[serde(default = "default_tf")]
    pub timeframe: String,
    pub strategy_id: String,
    #[serde(default)]
    pub params: Value,
    #[serde(default)]
    pub slippage_bps: Option<f64>,
    #[serde(default)]
    pub commission_bps: Option<f64>,
    #[serde(default)]
    pub n_folds: Option<usize>,
    #[serde(default)]
    pub hypothesis_id: Option<String>,
}

fn default_tf() -> String {
    "1d".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FalsificationRunResult {
    pub run_id: String,
    pub vault_id: String,
    pub symbol: String,
    pub timeframe: String,
    pub strategy_id: String,
    pub strategy_name: String,
    pub is_cutoff: String,
    pub params: Value,
    pub friction: FrictionConfig,
    pub scorecard: KillGateScorecard,
    pub walk_forward_folds: Vec<WalkForwardFold>,
    pub regime_blocks: Vec<RegimeBlock>,
    pub equity_curve: Vec<TimeValuePoint>,
    pub drawdown_curve: Vec<TimeValuePoint>,
    pub trade_markers: Vec<TradeMarker>,
    #[serde(default)]
    pub drawdown_events: Vec<DrawdownEvent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hypothesis_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canary_audit: Option<CanaryAuditReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ml_fold_boundaries: Vec<FoldRetrainMarker>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ml_confidence_curve: Vec<TimeValuePoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureDriver {
    pub feature: String,
    pub contribution: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldRetrainMarker {
    pub time: i64,
    pub date_str: String,
    pub fold_id: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalSignalPoint {
    pub time: i64,
    pub weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_id: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_drivers: Vec<FeatureDriver>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalExperimentRequest {
    pub title: String,
    pub vault_id: String,
    pub symbol: String,
    #[serde(default = "default_tf")]
    pub timeframe: String,
    #[serde(default)]
    pub signals: Vec<ExternalSignalPoint>,
    #[serde(default)]
    pub weights_parquet_path: Option<String>,
    #[serde(default)]
    pub hypothesis_id: Option<String>,
    #[serde(default = "default_ext_slip")]
    pub slippage_bps: f64,
    #[serde(default = "default_ext_comm")]
    pub commission_bps: f64,
    #[serde(default)]
    pub allow_short: bool,
    #[serde(default = "default_ext_folds")]
    pub n_folds: usize,
    #[serde(default)]
    pub notes: String,
}

fn default_ext_slip() -> f64 {
    3.0
}
fn default_ext_comm() -> f64 {
    1.0
}
fn default_ext_folds() -> usize {
    4
}

#[derive(Debug, Clone)]
pub struct SimulationOutput {
    pub n_obs: usize,
    pub periods_per_year: f64,
    pub sr_per_obs: f64,
    pub sr_ann: f64,
    pub skew: f64,
    pub kurt: f64,
    pub total_return: f64,
    pub max_drawdown: f64,
    pub trade_count: usize,
    pub mean_turnover: f64,
    pub regime_concentration: f64,
    pub net_returns: Vec<f64>,
    pub log_returns: Vec<f64>,
    pub eval_dates_sec: Vec<i64>,
    pub eval_date_labels: Vec<String>,
    pub equity_curve: Vec<TimeValuePoint>,
    pub drawdown_curve: Vec<TimeValuePoint>,
    pub trade_markers: Vec<TradeMarker>,
}

/// Exact port of `build-A-bot/src/lab/falsification.py:project_portfolio_weights` for long_only / directional.
pub fn project_weights(raw_weights: &[Vec<f64>], meta: &StrategySpecMeta) -> Vec<Vec<f64>> {
    let t_len = raw_weights.len();
    if t_len == 0 {
        return Vec::new();
    }
    let n_len = raw_weights[0].len();
    let mut proj = vec![vec![0.0f64; n_len]; t_len];

    for t in 0..t_len {
        let mut row = vec![0.0f64; n_len];
        let mut gross = 0.0;
        for j in 0..n_len {
            let mut w = raw_weights[t][j];
            if !w.is_finite() {
                w = 0.0;
            }
            w = w.clamp(-meta.max_position_weight, meta.max_position_weight);
            if !meta.allow_short {
                w = w.max(0.0);
            }
            row[j] = w;
            gross += w.abs();
        }
        if gross > meta.max_gross_leverage && gross > 1e-12 {
            let scale = meta.max_gross_leverage / gross;
            for w in &mut row {
                *w *= scale;
            }
        }
        proj[t] = row;
    }

    let cadence = meta.rebalance_cadence_bars;
    if cadence > 1 && t_len > 0 {
        let first_active = proj
            .iter()
            .position(|row| row.iter().any(|&w| w.abs() > 1e-12));
        if let Some(fa) = first_active {
            let mut current_w = proj[fa].clone();
            for (offset, slot) in proj[fa..t_len].iter_mut().enumerate() {
                if offset.is_multiple_of(cadence) {
                    current_w = slot.clone();
                }
                *slot = current_w.clone();
            }
        }
    }
    proj
}

/// Exact port of `build-A-bot/src/lab/falsification.py:_simulate_blinded_portfolio`.
pub fn simulate_panel_portfolio(
    panel: &VaultPanel,
    raw_weights: &[Vec<f64>],
    meta: &StrategySpecMeta,
    friction: &FrictionConfig,
    focus_symbol: &str,
) -> Result<SimulationOutput> {
    let proj = project_weights(raw_weights, meta);
    let t_len = panel.dates_sec.len();
    let n_len = panel.symbols.len();
    let delay = friction.delay_bars;
    let warmup = meta.feature_lookback_bars;

    if t_len <= warmup + delay + 7 {
        return Err(anyhow!(
            "Insufficient IS bars ({t_len}) for warmup={warmup} and delay={delay}"
        ));
    }
    let m_exec = t_len - 2 - delay;
    let k_len = m_exec - warmup;

    let cost_bps = friction.effective_cost_bps();
    let cost_rate = cost_bps * 1e-4;

    let focus_idx = panel
        .symbols
        .iter()
        .position(|s| s == focus_symbol)
        .unwrap_or(0);

    let mut w_prev_drifted = vec![0.0f64; n_len];
    let mut r_net = vec![0.0f64; k_len];
    let mut log_rets = vec![0.0f64; k_len];
    let mut turnovers = vec![0.0f64; k_len];
    let mut eval_dates_sec = Vec::with_capacity(k_len);
    let mut eval_date_labels = Vec::with_capacity(k_len);
    let mut equity_curve = Vec::with_capacity(k_len);
    let mut drawdown_curve = Vec::with_capacity(k_len);
    let mut trade_markers = Vec::new();

    let mut trade_count = 0usize;
    let mut eq = 1.0f64;
    let mut peak = 1.0f64;
    let mut max_dd = 0.0f64;

    for k in 0..k_len {
        let t = warmup + k;
        let w_cur = &proj[t];
        let prev_target: Option<&[f64]> = if k == 0 { None } else { Some(&proj[t - 1]) };

        let mut tau = 0.0;
        let mut r_gross = 0.0;
        let mut r_vec = vec![0.0f64; n_len];

        for j in 0..n_len {
            let p0 = panel.open[t + 1 + delay][j];
            let p1 = panel.open[t + 2 + delay][j];
            let r_j = if p0.is_finite() && p1.is_finite() && p0 > 0.0 {
                p1 / p0 - 1.0
            } else {
                0.0
            };
            r_vec[j] = r_j;
            tau += (w_cur[j] - w_prev_drifted[j]).abs();
            let pt = prev_target.map(|s| s[j]).unwrap_or(0.0);
            if (w_cur[j] - pt).abs() > 1e-4 {
                trade_count += 1;
            }
            r_gross += w_cur[j] * r_j;
        }

        // Record chart marker for focus symbol when its allocation shifts meaningfully
        let prev_focus = prev_target.map(|s| s[focus_idx]).unwrap_or(0.0);
        let cur_focus = w_cur[focus_idx];
        let delta_focus = cur_focus - prev_focus;
        let exec_time = panel.dates_sec[t + 1 + delay];
        if delta_focus.abs() > 0.015 || (prev_focus == 0.0 && cur_focus.abs() > 0.005) || (prev_focus.abs() > 0.005 && cur_focus == 0.0) {
            let (side, position, color, shape, text) = if cur_focus == 0.0 && prev_focus > 0.0 {
                ("EXIT", "aboveBar", "#f59e0b", "circle", "EXIT 0%".to_string())
            } else if delta_focus > 0.0 {
                (
                    "BUY",
                    "belowBar",
                    "#10b981",
                    "arrowUp",
                    format!("BUY {:.1}%", cur_focus * 100.0),
                )
            } else {
                (
                    "TRIM",
                    "aboveBar",
                    "#ef4444",
                    "arrowDown",
                    format!("TRIM {:.1}%", cur_focus * 100.0),
                )
            };
            trade_markers.push(TradeMarker {
                time: exec_time,
                position: position.to_string(),
                color: color.to_string(),
                shape: shape.to_string(),
                text,
                side: side.to_string(),
                weight: cur_focus,
            });
        }

        turnovers[k] = tau;
        r_net[k] = r_gross - tau * cost_rate;

        let denom = 1.0 + r_gross;
        if denom > 1e-9 {
            for j in 0..n_len {
                w_prev_drifted[j] = w_cur[j] * (1.0 + r_vec[j]) / denom;
            }
        } else {
            w_prev_drifted.fill(0.0);
        }

        let step = (1.0 + r_net[k]).max(1e-9);
        eq *= step;
        if eq > peak {
            peak = eq;
        }
        let dd = 1.0 - eq / peak;
        if dd > max_dd {
            max_dd = dd;
        }

        log_rets[k] = step.ln();
        let bar_sec = panel.dates_sec[t + 1 + delay];
        let bar_label = panel.date_labels[t + 1 + delay].clone();
        eval_dates_sec.push(bar_sec);
        eval_date_labels.push(bar_label);
        equity_curve.push(TimeValuePoint {
            time: bar_sec,
            value: eq,
        });
        drawdown_curve.push(TimeValuePoint {
            time: bar_sec,
            value: -dd * 100.0,
        });
    }

    let (mean, std_ddof1, skew, kurt) = sample_moments_biased(&r_net);
    let sr_per_obs = if std_ddof1 > 1e-15 && std_ddof1.is_finite() {
        mean / std_ddof1
    } else {
        0.0
    };
    let sr_ann = sr_per_obs * panel.periods_per_year.sqrt();
    let mean_turnover = turnovers.iter().sum::<f64>() / (k_len as f64);
    let regime_concentration = calendar_regime_concentration(&r_net, 4);
    let total_return = (eq - 1.0).max(-1.0);

    // Keep markers reasonably readable (cap at 180 evenly if ultra-noisy, preserving chronological order)
    if trade_markers.len() > 180 {
        let step = trade_markers.len() / 180 + 1;
        trade_markers = trade_markers
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % step == 0)
            .map(|(_, m)| m)
            .collect();
    }

    Ok(SimulationOutput {
        n_obs: k_len,
        periods_per_year: panel.periods_per_year,
        sr_per_obs,
        sr_ann,
        skew,
        kurt,
        total_return,
        max_drawdown: max_dd,
        trade_count,
        mean_turnover,
        regime_concentration,
        net_returns: r_net,
        log_returns: log_rets,
        eval_dates_sec,
        eval_date_labels,
        equity_curve,
        drawdown_curve,
        trade_markers,
    })
}

pub fn simulate_single_symbol(
    bars: &[OhlcvBar],
    raw_weights: &[f64],
    meta: &StrategySpecMeta,
    friction: &FrictionConfig,
) -> Result<SimulationOutput> {
    let t_len = bars.len();
    let delay = friction.delay_bars;
    let warmup = meta.feature_lookback_bars.min(t_len / 4);
    if t_len <= warmup + delay + 7 {
        return Err(anyhow!("Insufficient bars ({t_len}) for single-symbol simulation"));
    }

    let dates_sec: Vec<i64> = bars.iter().map(|b| b.time).collect();
    let periods_per_year = infer_periods_per_year(&dates_sec);
    let m_exec = t_len - 2 - delay;
    let k_len = m_exec - warmup;

    let cost_rate = friction.effective_cost_bps() * 1e-4;
    let mut w_prev = 0.0f64;
    let mut r_net = vec![0.0f64; k_len];
    let mut log_rets = vec![0.0f64; k_len];
    let mut turnovers = vec![0.0f64; k_len];
    let mut eval_dates_sec = Vec::with_capacity(k_len);
    let mut eval_date_labels = Vec::with_capacity(k_len);
    let mut equity_curve = Vec::with_capacity(k_len);
    let mut drawdown_curve = Vec::with_capacity(k_len);
    let mut trade_markers = Vec::new();

    let mut trade_count = 0usize;
    let mut eq = 1.0f64;
    let mut peak = 1.0f64;
    let mut max_dd = 0.0f64;

    for k in 0..k_len {
        let t = warmup + k;
        let w_cur = raw_weights[t].clamp(-meta.max_position_weight, meta.max_position_weight);
        let prev_t = if k == 0 { 0.0 } else { raw_weights[t - 1] };
        let p0 = bars[t + 1 + delay].open;
        let p1 = bars[t + 2 + delay].open;
        let r_asset = if p0 > 0.0 && p1 > 0.0 {
            p1 / p0 - 1.0
        } else {
            0.0
        };

        let tau = (w_cur - w_prev).abs();
        if (w_cur - prev_t).abs() > 1e-4 {
            trade_count += 1;
            let exec_time = bars[t + 1 + delay].time;
            let (side, position, color, shape, text) = if w_cur > 0.0 && prev_t <= 0.0 {
                ("BUY", "belowBar", "#10b981", "arrowUp", "LONG".to_string())
            } else if w_cur < 0.0 && prev_t >= 0.0 {
                ("SHORT", "aboveBar", "#ef4444", "arrowDown", "SHORT".to_string())
            } else {
                ("EXIT", "aboveBar", "#f59e0b", "circle", "FLAT".to_string())
            };
            trade_markers.push(TradeMarker {
                time: exec_time,
                position: position.to_string(),
                color: color.to_string(),
                shape: shape.to_string(),
                text,
                side: side.to_string(),
                weight: w_cur,
            });
        }

        let r_gross = w_cur * r_asset;
        r_net[k] = r_gross - tau * cost_rate;
        turnovers[k] = tau;

        let denom = 1.0 + r_gross;
        w_prev = if denom > 1e-9 {
            w_cur * (1.0 + r_asset) / denom
        } else {
            0.0
        };

        let step = (1.0 + r_net[k]).max(1e-9);
        eq *= step;
        if eq > peak {
            peak = eq;
        }
        let dd = 1.0 - eq / peak;
        if dd > max_dd {
            max_dd = dd;
        }

        log_rets[k] = step.ln();
        let bar_sec = bars[t + 1 + delay].time;
        eval_dates_sec.push(bar_sec);
        eval_date_labels.push(bars[t + 1 + delay].date_str.clone());
        equity_curve.push(TimeValuePoint {
            time: bar_sec,
            value: eq,
        });
        drawdown_curve.push(TimeValuePoint {
            time: bar_sec,
            value: -dd * 100.0,
        });
    }

    let (mean, std_ddof1, skew, kurt) = sample_moments_biased(&r_net);
    let sr_per_obs = if std_ddof1 > 1e-15 && std_ddof1.is_finite() {
        mean / std_ddof1
    } else {
        0.0
    };
    let sr_ann = sr_per_obs * periods_per_year.sqrt();
    let mean_turnover = turnovers.iter().sum::<f64>() / (k_len as f64);
    let regime_concentration = calendar_regime_concentration(&r_net, 4);
    let total_return = (eq - 1.0).max(-1.0);

    Ok(SimulationOutput {
        n_obs: k_len,
        periods_per_year,
        sr_per_obs,
        sr_ann,
        skew,
        kurt,
        total_return,
        max_drawdown: max_dd,
        trade_count,
        mean_turnover,
        regime_concentration,
        net_returns: r_net,
        log_returns: log_rets,
        eval_dates_sec,
        eval_date_labels,
        equity_curve,
        drawdown_curve,
        trade_markers,
    })
}

pub fn run_falsification_suite(
    vault_engine: &VaultEngine,
    strategy_registry: &StrategyRegistry,
    vault_root: &Path,
    req: &FalsificationRunRequest,
) -> Result<FalsificationRunResult> {
    let strategy = strategy_registry
        .get(&req.strategy_id)
        .ok_or_else(|| anyhow!("Unknown strategy_id '{}'", req.strategy_id))?;
    run_falsification_with_strategy(vault_engine, strategy.as_ref(), vault_root, req)
}

pub fn run_falsification_with_strategy(
    vault_engine: &VaultEngine,
    strategy: &dyn Strategy,
    vault_root: &Path,
    req: &FalsificationRunRequest,
) -> Result<FalsificationRunResult> {
    run_falsification_with_strategy_and_history(vault_engine, strategy, vault_root, req, None)
}

pub fn run_falsification_with_strategy_and_history(
    vault_engine: &VaultEngine,
    strategy: &dyn Strategy,
    vault_root: &Path,
    req: &FalsificationRunRequest,
    historical_vault_srs: Option<&[f64]>,
) -> Result<FalsificationRunResult> {
    let meta = strategy.meta();
    let tf = Timeframe::parse(&req.timeframe)?;

    let mut friction = meta.default_friction.clone();
    if let Some(sb) = req.slippage_bps {
        friction.slippage_bps = sb.max(0.0);
    }
    if let Some(cb) = req.commission_bps {
        friction.commission_bps = cb.max(0.0);
    }
    if friction.slippage_bps + friction.commission_bps <= 0.0 {
        return Err(anyhow!("Zero-cost simulations are disallowed (slippage + commission must be > 0)"));
    }

    let n_folds = req.n_folds.unwrap_or(4).clamp(2, 8);
    let kill = meta.kill_criteria.clone();

    let (
        base_sim,
        min_2x_sr_ann,
        pert_srs,
        pbo_log_rets,
        causality_diff,
        is_cutoff,
        purge_bars,
        drawdown_events,
    ) =
        match meta.scope {
            StrategyScope::MultiAssetVault => {
                let vault_meta = vault_engine
                    .get_metadata(&req.vault_id)
                    .ok_or_else(|| anyhow!("Unknown vault_id '{}'", req.vault_id))?;
                let spec_purge = meta.max_holding_bars + friction.delay_bars;
                let extra_purge = spec_purge.saturating_sub(vault_meta.purge_bars);

                // Strictly IS-only load via pyrite-core vault engine
                let panel = vault_engine.load_panel_is(&req.vault_id, extra_purge)?;
                let raw_base = strategy.generate_panel_weights(&panel, &req.params)?;
                let base_sim =
                    simulate_panel_portfolio(&panel, &raw_base, &meta, &friction, &req.symbol)?;

                // Causality prefix-truncation check at 60% cutpoint
                let causality_diff = check_panel_prefix_causality(
                    strategy,
                    &panel,
                    &raw_base,
                    &req.params,
                )?;

                // 2x friction torture (delay=0 and delay=1)
                let f_2x_d0 = friction.stressed_2x(0);
                let f_2x_d1 = friction.stressed_2x(1);
                let sim_2x_d0 =
                    simulate_panel_portfolio(&panel, &raw_base, &meta, &f_2x_d0, &req.symbol)?;
                let sim_2x_d1 =
                    simulate_panel_portfolio(&panel, &raw_base, &meta, &f_2x_d1, &req.symbol)?;
                let min_2x = sim_2x_d0.sr_ann.min(sim_2x_d1.sr_ann);

                // Neighborhood perturbations
                let perts = strategy.perturbation_params(&req.params);
                let mut pert_srs = Vec::new();
                let mut pbo_cols = vec![base_sim.log_returns.clone()];
                for p in &perts {
                    if let Ok(rw) = strategy.generate_panel_weights(&panel, p) {
                        if let Ok(psim) =
                            simulate_panel_portfolio(&panel, &rw, &meta, &friction, &req.symbol)
                        {
                            pert_srs.push(psim.sr_ann);
                            pbo_cols.push(psim.log_returns);
                        }
                    }
                }

                let dd_events = detect_drawdown_events(&base_sim.equity_curve, None, 6);

                (
                    base_sim,
                    min_2x,
                    pert_srs,
                    pbo_cols,
                    causality_diff,
                    panel.is_cutoff,
                    panel.purge_bars,
                    dd_events,
                )
            }
            StrategyScope::SingleSymbol => {
                // Strictly IS-only load (oos_override = None)
                let bar_res =
                    vault_engine.load_bars(&req.vault_id, &req.symbol, tf, None, None, None)?;
                let bars = &bar_res.bars;
                let raw_base = strategy.generate_symbol_weights(bars, &req.params)?;
                let base_sim = simulate_single_symbol(bars, &raw_base, &meta, &friction)?;

                let causality_diff = check_symbol_prefix_causality(
                    strategy,
                    bars,
                    &raw_base,
                    &req.params,
                )?;

                let f_2x_d0 = friction.stressed_2x(0);
                let f_2x_d1 = friction.stressed_2x(1);
                let sim_2x_d0 = simulate_single_symbol(bars, &raw_base, &meta, &f_2x_d0)?;
                let sim_2x_d1 = simulate_single_symbol(bars, &raw_base, &meta, &f_2x_d1)?;
                let min_2x = sim_2x_d0.sr_ann.min(sim_2x_d1.sr_ann);

                let perts = strategy.perturbation_params(&req.params);
                let mut pert_srs = Vec::new();
                let mut pbo_cols = vec![base_sim.log_returns.clone()];
                for p in &perts {
                    if let Ok(rw) = strategy.generate_symbol_weights(bars, p) {
                        if let Ok(psim) = simulate_single_symbol(bars, &rw, &meta, &friction) {
                            pert_srs.push(psim.sr_ann);
                            pbo_cols.push(psim.log_returns);
                        }
                    }
                }

                let dd_events = detect_drawdown_events(&base_sim.equity_curve, Some(bars), 6);

                (
                    base_sim,
                    min_2x,
                    pert_srs,
                    pbo_cols,
                    causality_diff,
                    bar_res.is_cutoff,
                    20usize,
                    dd_events,
                )
            }
        };

    let median_pert_sr = if pert_srs.is_empty() {
        0.0
    } else {
        let mut sorted = pert_srs.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            sorted[mid]
        } else {
            0.5 * (sorted[mid - 1] + sorted[mid])
        }
    };

    let pbo = compute_matrix_pbo(&pbo_log_rets, true);

    // Unified DSR trial lookup: prefer Pyrite's SQLite unified ledger when passed, else fallback to legacy build-A-bot ledger
    let mut trial_srs = match historical_vault_srs {
        Some(srs) if !srs.is_empty() => srs.to_vec(),
        _ => read_ledger_selection_srs(vault_root, &req.vault_id),
    };
    if trial_srs.is_empty() {
        trial_srs.push(base_sim.sr_per_obs);
        for &psr in &pert_srs {
            trial_srs.push(psr / base_sim.periods_per_year.sqrt());
        }
    }
    let dsr_n_trials = trial_srs.len().max(1);
    let (_, _, var_eff) = effective_var_sr(&trial_srs, base_sim.n_obs);
    let dsr = deflated_sharpe_ratio(
        base_sim.sr_per_obs,
        dsr_n_trials,
        base_sim.n_obs,
        base_sim.skew,
        base_sim.kurt,
        Some(var_eff),
    );
    let hlz_haircut_sr = hlz_haircut_sharpe(
        base_sim.sr_per_obs,
        dsr_n_trials,
        base_sim.skew,
        base_sim.kurt,
        base_sim.n_obs,
    ) * base_sim.periods_per_year.sqrt();

    let scorecard = build_scorecard(
        &base_sim,
        min_2x_sr_ann,
        median_pert_sr,
        dsr,
        dsr_n_trials,
        pbo,
        hlz_haircut_sr,
        causality_diff,
        &kill,
    );

    let walk_forward_folds = evaluate_walk_forward_folds(
        &base_sim.net_returns,
        &base_sim.eval_dates_sec,
        &base_sim.eval_date_labels,
        base_sim.periods_per_year,
        n_folds,
        purge_bars,
    );
    let regime_blocks = evaluate_regime_blocks(
        &base_sim.net_returns,
        &base_sim.eval_date_labels,
        base_sim.periods_per_year,
        4,
    );

    let run_id = format!(
        "run_{}_{}",
        req.strategy_id,
        chrono::Utc::now().timestamp_millis()
    );

    Ok(FalsificationRunResult {
        run_id,
        vault_id: req.vault_id.clone(),
        symbol: req.symbol.clone(),
        timeframe: tf.as_str().to_string(),
        strategy_id: meta.id,
        strategy_name: meta.name,
        is_cutoff,
        params: req.params.clone(),
        friction,
        scorecard,
        walk_forward_folds,
        regime_blocks,
        equity_curve: base_sim.equity_curve,
        drawdown_curve: base_sim.drawdown_curve,
        trade_markers: base_sim.trade_markers,
        drawdown_events,
        hypothesis_id: req.hypothesis_id.clone(),
        canary_audit: None,
        ml_fold_boundaries: Vec::new(),
        ml_confidence_curve: Vec::new(),
    })
}

/// Evaluate externally generated causal model weights (e.g. from an LLM-trained ML model via MCP)
/// strictly inside the vault's IS ceiling with full realistic execution, 2x friction stress,
/// walk-forward folds, DSR, regime concentration, and severe drawdown detection.
pub fn evaluate_external_experiment(
    vault_engine: &VaultEngine,
    vault_root: &Path,
    req: &ExternalExperimentRequest,
) -> Result<FalsificationRunResult> {
    evaluate_external_experiment_with_options(vault_engine, vault_root, req, None, None)
}

pub fn evaluate_external_experiment_with_options(
    vault_engine: &VaultEngine,
    vault_root: &Path,
    req: &ExternalExperimentRequest,
    historical_vault_srs: Option<&[f64]>,
    canary_audit: Option<CanaryAuditReport>,
) -> Result<FalsificationRunResult> {
    let loaded_signals: Vec<ExternalSignalPoint> = if !req.signals.is_empty() {
        req.signals.clone()
    } else if let Some(pq_path) = req.weights_parquet_path.as_deref() {
        load_weights_parquet(Path::new(pq_path))?
    } else {
        return Err(anyhow!(
            "Either 'signals' array or 'weights_parquet_path' must be provided"
        ));
    };

    if loaded_signals.is_empty() {
        return Err(anyhow!("signals list cannot be empty"));
    }
    if req.slippage_bps + req.commission_bps <= 0.0 {
        return Err(anyhow!(
            "Zero-cost simulations are disallowed (slippage_bps + commission_bps must be > 0)"
        ));
    }

    let tf = Timeframe::parse(&req.timeframe)?;
    let bar_res = vault_engine.load_bars(&req.vault_id, &req.symbol, tf, None, None, None)?;
    let bars = &bar_res.bars;
    if bars.len() < 30 {
        return Err(anyhow!("Insufficient IS bars ({}) for evaluation", bars.len()));
    }

    // Align external signals strictly onto IS bars (anything past IS cutoff is ignored!)
    let mut sig_sorted = loaded_signals;
    sig_sorted.sort_by_key(|s| s.time);

    let mut raw_weights = vec![0.0f64; bars.len()];
    let mut aligned_signals: Vec<Option<ExternalSignalPoint>> = vec![None; bars.len()];
    let mut ml_fold_boundaries = Vec::new();
    let mut ml_confidence_curve = Vec::new();
    let mut last_fold: Option<i32> = None;

    let mut si = 0usize;
    let mut last_w = 0.0f64;
    let mut last_sig: Option<ExternalSignalPoint> = None;
    for (i, b) in bars.iter().enumerate() {
        let mut matched_exact: Option<ExternalSignalPoint> = None;
        while si < sig_sorted.len() && sig_sorted[si].time <= b.time {
            let mut sig = sig_sorted[si].clone();
            let mut w = sig.weight;
            if !w.is_finite() {
                w = 0.0;
            }
            if !req.allow_short {
                w = w.max(0.0);
            }
            w = w.clamp(-1.0, 1.0);
            sig.weight = w;
            last_w = w;
            matched_exact = Some(sig.clone());
            last_sig = Some(sig);
            si += 1;
        }
        raw_weights[i] = last_w;
        let cur_sig = matched_exact.or_else(|| last_sig.clone());
        if let Some(ref s) = cur_sig {
            if let Some(fid) = s.fold_id {
                if last_fold != Some(fid) {
                    ml_fold_boundaries.push(FoldRetrainMarker {
                        time: b.time,
                        date_str: b.date_str.clone(),
                        fold_id: fid,
                    });
                    last_fold = Some(fid);
                }
            }
            if let Some(val) = s.confidence.or(s.raw_prob) {
                if val.is_finite() {
                    ml_confidence_curve.push(TimeValuePoint {
                        time: b.time,
                        value: val,
                    });
                }
            }
        }
        aligned_signals[i] = cur_sig;
    }

    let friction = FrictionConfig {
        slippage_bps: req.slippage_bps.max(0.0),
        commission_bps: req.commission_bps.max(0.0),
        spread_mult: 1.0,
        delay_bars: 0,
    };

    let meta = StrategySpecMeta {
        id: format!(
            "ext_{}",
            req.title
                .to_lowercase()
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect::<String>()
                .trim_matches('_')
        ),
        name: format!("{} [External Model]", req.title),
        description: if req.notes.is_empty() {
            "External model weights submitted via Pyrite MCP / API and audited strictly on IS data."
                .to_string()
        } else {
            req.notes.clone()
        },
        scope: StrategyScope::SingleSymbol,
        reference_blueprint: "External Model Submission (MCP / CLI Runner)".to_string(),
        recommended_vaults: vec![req.vault_id.clone()],
        allow_short: req.allow_short,
        max_gross_leverage: 1.0,
        max_position_weight: 1.0,
        rebalance_cadence_bars: 1,
        feature_lookback_bars: 0,
        max_holding_bars: 20,
        default_friction: friction.clone(),
        kill_criteria: KillCriteriaConfig::default(),
        param_schema: Vec::new(),
    };

    let base_sim = simulate_single_symbol(bars, &raw_weights, &meta, &friction)?;
    let sim_2x_d0 = simulate_single_symbol(bars, &raw_weights, &meta, &friction.stressed_2x(0))?;
    let sim_2x_d1 = simulate_single_symbol(bars, &raw_weights, &meta, &friction.stressed_2x(1))?;
    let min_2x = sim_2x_d0.sr_ann.min(sim_2x_d1.sr_ann);

    // Perturb signal scaling/smoothing as stability proxy for external weights
    let scaled_down: Vec<f64> = raw_weights.iter().map(|&w| w * 0.8).collect();
    let lag1: Vec<f64> = (0..raw_weights.len())
        .map(|i| if i == 0 { 0.0 } else { raw_weights[i - 1] })
        .collect();
    let mut pbo_cols = vec![base_sim.log_returns.clone()];
    let mut pert_srs = Vec::new();
    for alt in [&scaled_down, &lag1] {
        if let Ok(psim) = simulate_single_symbol(bars, alt, &meta, &friction) {
            pert_srs.push(psim.sr_ann);
            pbo_cols.push(psim.log_returns);
        }
    }
    let median_pert_sr = if pert_srs.is_empty() {
        0.0
    } else {
        pert_srs.iter().sum::<f64>() / (pert_srs.len() as f64)
    };
    let pbo = compute_matrix_pbo(&pbo_cols, true);

    let mut trial_srs = match historical_vault_srs {
        Some(srs) if !srs.is_empty() => srs.to_vec(),
        _ => read_ledger_selection_srs(vault_root, &req.vault_id),
    };
    if trial_srs.is_empty() {
        trial_srs.push(base_sim.sr_per_obs);
        for &psr in &pert_srs {
            trial_srs.push(psr / base_sim.periods_per_year.sqrt());
        }
    }
    let dsr_n_trials = trial_srs.len().max(1);
    let (_, _, var_eff) = effective_var_sr(&trial_srs, base_sim.n_obs);
    let dsr = deflated_sharpe_ratio(
        base_sim.sr_per_obs,
        dsr_n_trials,
        base_sim.n_obs,
        base_sim.skew,
        base_sim.kurt,
        Some(var_eff),
    );
    let hlz_haircut_sr = hlz_haircut_sharpe(
        base_sim.sr_per_obs,
        dsr_n_trials,
        base_sim.skew,
        base_sim.kurt,
        base_sim.n_obs,
    ) * base_sim.periods_per_year.sqrt();

    let effective_canary = canary_audit.unwrap_or_else(CanaryAuditReport::unverified_no_runner);
    let causality_diff_for_card = if effective_canary.max_abs_diff.is_finite() {
        effective_canary.max_abs_diff
    } else {
        1.0
    };

    let mut scorecard = build_scorecard(
        &base_sim,
        min_2x,
        median_pert_sr,
        dsr,
        dsr_n_trials,
        pbo,
        hlz_haircut_sr,
        causality_diff_for_card,
        &meta.kill_criteria,
    );

    // Override the causality gate strictly according to the Truncated-Prefix Canary verdict (ADR-003)
    if let Some(c_gate) = scorecard.gates.iter_mut().find(|g| g.gate_id == "causality") {
        c_gate.threshold = effective_canary.tolerance;
        c_gate.passed = effective_canary.passed;
        c_gate.observed = if effective_canary.max_abs_diff.is_finite() {
            effective_canary.max_abs_diff
        } else {
            -1.0
        };
        c_gate.detail = format!(
            "[{}] {}",
            effective_canary.status, effective_canary.detail
        );
    }
    scorecard.passed_gates = scorecard.gates.iter().filter(|g| g.passed).count();
    scorecard.verdict = if scorecard.passed_gates == scorecard.total_gates {
        "SURVIVED_IS_GATES".to_string()
    } else {
        "FALSIFIED_IS".to_string()
    };

    let n_folds = req.n_folds.clamp(2, 8);
    let walk_forward_folds = evaluate_walk_forward_folds(
        &base_sim.net_returns,
        &base_sim.eval_dates_sec,
        &base_sim.eval_date_labels,
        base_sim.periods_per_year,
        n_folds,
        20,
    );
    let regime_blocks = evaluate_regime_blocks(
        &base_sim.net_returns,
        &base_sim.eval_date_labels,
        base_sim.periods_per_year,
        4,
    );
    let mut drawdown_events = detect_drawdown_events(&base_sim.equity_curve, Some(bars), 6);

    // Enrich severe drawdown events with ML probabilities & Top-3 SHAP feature drivers (P3=Option B)
    let sig_by_time: std::collections::HashMap<i64, ExternalSignalPoint> = bars
        .iter()
        .zip(aligned_signals.iter())
        .filter_map(|(b, opt)| opt.as_ref().map(|s| (b.time, s.clone())))
        .collect();
    for ev in &mut drawdown_events {
        if let Some(sig) = sig_by_time.get(&ev.worst_bar_time) {
            ev.worst_bar_prob = sig.raw_prob;
            ev.worst_bar_confidence = sig.confidence;
            ev.worst_bar_drivers = sig.top_drivers.iter().take(3).cloned().collect();
        }
    }

    let run_id = format!(
        "ext_run_{}",
        chrono::Utc::now().timestamp_millis()
    );

    Ok(FalsificationRunResult {
        run_id,
        vault_id: req.vault_id.clone(),
        symbol: req.symbol.clone(),
        timeframe: tf.as_str().to_string(),
        strategy_id: meta.id,
        strategy_name: meta.name,
        is_cutoff: bar_res.is_cutoff,
        params: serde_json::json!({
            "source": "external_model",
            "signals_submitted": sig_sorted.len(),
            "hypothesis_id": req.hypothesis_id,
            "notes": req.notes,
        }),
        friction,
        scorecard,
        walk_forward_folds,
        regime_blocks,
        equity_curve: base_sim.equity_curve,
        drawdown_curve: base_sim.drawdown_curve,
        trade_markers: base_sim.trade_markers,
        drawdown_events,
        hypothesis_id: req.hypothesis_id.clone(),
        canary_audit: Some(effective_canary),
        ml_fold_boundaries,
        ml_confidence_curve,
    })
}

fn check_panel_prefix_causality(
    strategy: &dyn Strategy,
    panel: &VaultPanel,
    w_full: &[Vec<f64>],
    params: &Value,
) -> Result<f64> {
    let t_len = panel.dates_sec.len();
    let cut = ((t_len as f64) * 0.60).round() as usize;
    if cut < 10 || cut >= t_len {
        return Ok(0.0);
    }
    let trunc = VaultPanel {
        dataset_id: panel.dataset_id.clone(),
        dates_sec: panel.dates_sec[..cut].to_vec(),
        date_labels: panel.date_labels[..cut].to_vec(),
        symbols: panel.symbols.clone(),
        present: panel.present[..cut].to_vec(),
        sectors: panel.sectors[..cut].to_vec(),
        open: panel.open[..cut].to_vec(),
        high: panel.high[..cut].to_vec(),
        low: panel.low[..cut].to_vec(),
        close: panel.close[..cut].to_vec(),
        volume: panel.volume[..cut].to_vec(),
        vix: panel.vix[..cut].to_vec(),
        is_perp: panel.is_perp.clone(),
        funding_7d_ann: panel.funding_7d_ann[..cut].to_vec(),
        is_cutoff: panel.is_cutoff.clone(),
        purge_bars: panel.purge_bars,
        embargo_bars: panel.embargo_bars,
        periods_per_year: panel.periods_per_year,
    };
    let w_trunc = strategy.generate_panel_weights(&trunc, params)?;
    let mut max_diff = 0.0f64;
    for t in 0..cut {
        for j in 0..panel.symbols.len() {
            let d = (w_full[t][j] - w_trunc[t][j]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
    }
    Ok(max_diff)
}

fn check_symbol_prefix_causality(
    strategy: &dyn Strategy,
    bars: &[OhlcvBar],
    w_full: &[f64],
    params: &Value,
) -> Result<f64> {
    let cut = ((bars.len() as f64) * 0.60).round() as usize;
    if cut < 10 || cut >= bars.len() {
        return Ok(0.0);
    }
    let w_trunc = strategy.generate_symbol_weights(&bars[..cut], params)?;
    let mut max_diff = 0.0f64;
    for t in 0..cut {
        let d = (w_full[t] - w_trunc[t]).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    Ok(max_diff)
}

fn read_ledger_selection_srs(vault_root: &Path, dataset_id: &str) -> Vec<f64> {
    let db_path = vault_root.join("trial_ledger.sqlite3");
    if !db_path.is_file() {
        return Vec::new();
    }
    let Ok(conn) = Connection::open_with_flags(&db_path, OpenFlags::SQLITE_OPEN_READ_ONLY) else {
        return Vec::new();
    };
    let Ok(mut stmt) = conn.prepare(
        "SELECT sr_per_obs FROM trials \
         WHERE trial_id IN ( \
             SELECT MAX(trial_id) FROM trials \
             WHERE dataset_id = ?1 AND trial_kind = 'baseline_selection' \
             GROUP BY signal_code_hash, params_hash \
         ) ORDER BY trial_id ASC",
    ) else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map([dataset_id], |r| r.get::<_, f64>(0)) else {
        return Vec::new();
    };
    rows.filter_map(|r| r.ok()).filter(|v| v.is_finite()).collect()
}

#[allow(clippy::too_many_arguments)]
fn build_scorecard(
    sim: &SimulationOutput,
    min_2x_sr: f64,
    median_pert_sr: f64,
    dsr: f64,
    dsr_n_trials: usize,
    pbo: f64,
    hlz_haircut_sr: f64,
    causality_diff: f64,
    kill: &KillCriteriaConfig,
) -> KillGateScorecard {
    let gates = vec![
        KillGateCheck {
            gate_id: "causality".to_string(),
            label: "Prefix Causality Invariance".to_string(),
            observed: causality_diff,
            threshold: 1e-12,
            comparator: "<=".to_string(),
            passed: causality_diff.is_finite() && causality_diff <= 1e-12,
            detail: format!("max |Δw| = {:.2e} (60% cutpoint)", causality_diff),
        },
        KillGateCheck {
            gate_id: "dsr".to_string(),
            label: "Deflated Sharpe Ratio (DSR)".to_string(),
            observed: dsr,
            threshold: kill.min_dsr,
            comparator: ">=".to_string(),
            passed: dsr.is_finite() && dsr >= kill.min_dsr,
            detail: format!("DSR = {:.4} at N={} trials", dsr, dsr_n_trials),
        },
        KillGateCheck {
            gate_id: "pbo".to_string(),
            label: "CSCV Overfitting Prob (PBO)".to_string(),
            observed: pbo,
            threshold: kill.max_pbo,
            comparator: "<=".to_string(),
            passed: pbo.is_finite() && pbo <= kill.max_pbo,
            detail: format!("PBO = {:.4} (8-block symmetric CSCV)", pbo),
        },
        KillGateCheck {
            gate_id: "friction_2x".to_string(),
            label: "2x Friction Torture SR".to_string(),
            observed: min_2x_sr,
            threshold: kill.min_sharpe_after_2x_friction,
            comparator: ">=".to_string(),
            passed: min_2x_sr.is_finite() && min_2x_sr >= kill.min_sharpe_after_2x_friction,
            detail: format!("min(d=0, d=1) SR_ann = {:+.4}", min_2x_sr),
        },
        KillGateCheck {
            gate_id: "perturbation".to_string(),
            label: "Neighborhood Perturbation SR".to_string(),
            observed: median_pert_sr,
            threshold: 0.0,
            comparator: ">".to_string(),
            passed: median_pert_sr.is_finite() && median_pert_sr > 0.0,
            detail: format!("median +/-15% param SR_ann = {:+.4}", median_pert_sr),
        },
        KillGateCheck {
            gate_id: "max_drawdown".to_string(),
            label: "Max Drawdown Ceiling".to_string(),
            observed: sim.max_drawdown,
            threshold: kill.max_drawdown,
            comparator: "<=".to_string(),
            passed: sim.max_drawdown <= kill.max_drawdown,
            detail: format!(
                "MaxDD = {:.2}% <= {:.1}%",
                sim.max_drawdown * 100.0,
                kill.max_drawdown * 100.0
            ),
        },
        KillGateCheck {
            gate_id: "regime_concentration".to_string(),
            label: "4-Block Regime Concentration".to_string(),
            observed: sim.regime_concentration,
            threshold: kill.max_regime_concentration,
            comparator: "<=".to_string(),
            passed: sim.regime_concentration <= kill.max_regime_concentration,
            detail: format!(
                "RegConc = {:.4} <= {:.2}",
                sim.regime_concentration, kill.max_regime_concentration
            ),
        },
    ];

    let passed_gates = gates.iter().filter(|g| g.passed).count();
    let total_gates = gates.len();
    let verdict = if passed_gates == total_gates {
        "SURVIVED_IS_GATES"
    } else {
        "FALSIFIED_IS"
    };

    KillGateScorecard {
        verdict: verdict.to_string(),
        passed_gates,
        total_gates,
        n_obs: sim.n_obs,
        periods_per_year: sim.periods_per_year,
        sr_per_obs: sim.sr_per_obs,
        sr_annualized: sim.sr_ann,
        skew: sim.skew,
        kurt: sim.kurt,
        total_return: sim.total_return,
        max_drawdown: sim.max_drawdown,
        trade_count: sim.trade_count,
        mean_turnover: sim.mean_turnover,
        max_regime_concentration: sim.regime_concentration,
        min_2x_friction_sharpe_ann: min_2x_sr,
        median_perturbation_sharpe_ann: median_pert_sr,
        dsr,
        dsr_n_trials,
        pbo,
        hlz_haircut_sr,
        causality_prefix_max_diff: causality_diff,
        gates,
    }
}
