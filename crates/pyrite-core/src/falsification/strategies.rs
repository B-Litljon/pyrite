//! Core `Strategy` trait, transaction-cost & kill-gate configurations, registry, and 8 native Rust reference strategies.
//!
//! # Plain-English Role
//! `strategies` defines what a testable trading hypothesis looks like inside Pyrite and ships 8
//! strictly causal, pure-Rust reference strategies ported from `build-A-bot`. Two are cross-sectional
//! multi-asset portfolio allocators (`etf20_cand_03` sector risk parity and `cry_cand_03` spot crypto
//! TSMOM) and six are single-symbol technical and regime-routing baselines (Donchian breakout, dual
//! SMA crossover, Bollinger breakout, RSI mean reversion, MACD + 50-EMA momentum, and the NATR/PPO
//! causal regime router). Together they provide deterministic falsification benchmarks across every
//! asset class and timeframe.
//!
//! # Exact Mechanism
//! - **Unified `Strategy` Contract**: Each implementation declares self-describing `StrategySpecMeta`
//!   (scope, leverage/weight caps, rebalance cadence, warm-up lookback, `FrictionConfig`,
//!   `KillCriteriaConfig`, and `ParamSchema`) and generates unlevered causal target weights—either a
//!   `T x N` matrix (`generate_panel_weights` for `MultiAssetVault`) or a length-`T` vector
//!   (`generate_symbol_weights` for `SingleSymbol`).
//! - **Automatic Neighborhood Perturbation (`Strategy::perturbation_params`)**: Perturbs up to two
//!   leading numeric parameters by `+/-15%` (up to 4 neighbors) within their schema bounds so
//!   `runner` can test parameter-cliff fragility and 8-block symmetric CSCV PBO automatically.
//! - **Strict Causality**: Every strategy computes bar `t` weights exclusively from prices and
//!   covariates observed at or before bar `t` close; `runner` then executes weight `w[t]` at
//!   `open[t + 1 + delay] -> open[t + 2 + delay]`, verified at runtime by prefix-truncation invariance.

use crate::indicators::atr_bands::compute_wilder_atr;
use crate::indicators::{
    compute_ema_series, compute_sma_series, param_f64, param_i64, ParamSchema, ParamType,
};
use crate::vault::{OhlcvBar, VaultPanel};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Execution universe scope of a `Strategy` (`T x N` cross-sectional vault panel vs single-symbol bar series).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrategyScope {
    /// Cross-sectional multi-asset allocator operating on an entire `VaultPanel` simultaneously.
    MultiAssetVault,
    /// Single-instrument directional strategy operating on a resampled `&[OhlcvBar]` slice.
    SingleSymbol,
}

/// Transaction-cost and execution-latency assumptions applied to turnover during simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrictionConfig {
    /// One-way market impact / half-spread slippage in basis points (`1 bps = 0.01%`).
    pub slippage_bps: f64,
    /// One-way exchange / brokerage commission in basis points.
    pub commission_bps: f64,
    /// Multiplicative spread-regime scalar applied to `slippage_bps` (`1.0` for baseline).
    pub spread_mult: f64,
    /// Additional whole-bar execution delay beyond standard next-open (`t + 1`) execution.
    pub delay_bars: usize,
}

impl FrictionConfig {
    /// Total one-way turnover cost in basis points (`slippage_bps * spread_mult + commission_bps`).
    pub fn effective_cost_bps(&self) -> f64 {
        self.slippage_bps * self.spread_mult + self.commission_bps
    }

    /// Construct a `2x` friction-torture configuration doubling both slippage and commission and adding `extra_delay` bars.
    pub fn stressed_2x(&self, extra_delay: usize) -> Self {
        Self {
            slippage_bps: self.slippage_bps * 2.0,
            commission_bps: self.commission_bps * 2.0,
            spread_mult: self.spread_mult,
            delay_bars: self.delay_bars + extra_delay,
        }
    }
}

/// Quantitative pass/fail thresholds defining Pyrite's in-sample falsification kill gates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KillCriteriaConfig {
    /// Minimum Bailey & López de Prado Deflated Sharpe Ratio probability (`0.95`).
    pub min_dsr: f64,
    /// Maximum Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting (`0.25`).
    pub max_pbo: f64,
    /// Minimum annualized Sharpe ratio required under `2x` friction torture across `delay in {0, 1}` (`0.50`).
    pub min_sharpe_after_2x_friction: f64,
    /// Maximum tolerable peak-to-trough equity drawdown fraction (`0.25` = `25%`).
    pub max_drawdown: f64,
    /// Reference minimum trade count for statistical sample adequacy (`30`).
    pub min_oos_trades: usize,
    /// Maximum share of positive cumulative P&L permitted from any single 4-block calendar era (`0.60`).
    pub max_regime_concentration: f64,
}

impl Default for KillCriteriaConfig {
    fn default() -> Self {
        Self {
            min_dsr: 0.95,
            max_pbo: 0.25,
            min_sharpe_after_2x_friction: 0.50,
            max_drawdown: 0.25,
            min_oos_trades: 30,
            max_regime_concentration: 0.60,
        }
    }
}

/// Complete declarative specification, risk limits, friction defaults, and parameter schema for a `Strategy`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategySpecMeta {
    /// Unique stable snake_case strategy identifier.
    pub id: String,
    /// Human-readable display title.
    pub name: String,
    /// Summary of the strategy's signal logic and risk management.
    pub description: String,
    /// Execution universe (`MultiAssetVault` or `SingleSymbol`).
    pub scope: StrategyScope,
    /// Provenance pointer to the original `build-A-bot` Python blueprint or trial number.
    pub reference_blueprint: String,
    /// List of vault `dataset_id`s best suited to this strategy's asset-class assumptions.
    pub recommended_vaults: Vec<String>,
    /// Whether negative target weights (short positions) are permitted after weight projection.
    pub allow_short: bool,
    /// Maximum sum of absolute portfolio weights (`sum_j |w_j|`) enforced by `project_weights`.
    pub max_gross_leverage: f64,
    /// Maximum absolute weight (`|w_j|`) permitted on any single instrument.
    pub max_position_weight: f64,
    /// Bar interval between portfolio rebalances (`1` = every bar, `10` = every 10 trading days).
    pub rebalance_cadence_bars: usize,
    /// Initial warm-up bars skipped before performance measurement begins (and used to compute `extra_purge`).
    pub feature_lookback_bars: usize,
    /// Typical maximum holding horizon in bars (added to `delay_bars` when computing panel boundary purge).
    pub max_holding_bars: usize,
    /// Baseline transaction-cost assumptions for this strategy's asset class.
    pub default_friction: FrictionConfig,
    /// Kill-gate thresholds applied when grading this strategy's `KillGateScorecard`.
    pub kill_criteria: KillCriteriaConfig,
    /// Configurable parameters exposed in the UI and perturbed during CSCV PBO / stability audits.
    pub param_schema: Vec<ParamSchema>,
}

/// Core trait implemented by all native Rust and compiled DSL strategies evaluated by Pyrite's falsification runner.
pub trait Strategy: Send + Sync {
    /// Return static metadata, risk bounds, default friction, kill criteria, and parameter schemas.
    fn meta(&self) -> StrategySpecMeta;

    /// Generate T x N raw target portfolio weights for MultiAssetVault strategies.
    fn generate_panel_weights(&self, panel: &VaultPanel, params: &Value) -> Result<Vec<Vec<f64>>>;

    /// Generate T-length position weights (-1..+1) for SingleSymbol strategies.
    fn generate_symbol_weights(&self, _bars: &[OhlcvBar], _params: &Value) -> Result<Vec<f64>> {
        Ok(Vec::new())
    }

    /// Generate deterministic neighborhood parameter perturbations for CSCV PBO & stability audit.
    fn perturbation_params(&self, base_params: &Value) -> Vec<Value> {
        let meta = self.meta();
        let mut out = Vec::new();
        let base_map = base_params.as_object().cloned().unwrap_or_default();

        // Perturb the leading numeric parameters by `+/-15%` (collecting up to 4 distinct neighbors)
        // to test whether the strategy sits on a razor-thin overfitted spike or a broad plateau.
        for schema in &meta.param_schema {
            if out.len() >= 4 {
                break;
            }
            match &schema.param_type {
                ParamType::Int { min, max, .. } => {
                    let cur = param_i64(
                        base_params,
                        &schema.key,
                        schema.default_value.as_i64().unwrap_or(*min),
                        *min,
                        *max,
                    );
                    let delta = ((cur as f64) * 0.15).round().abs().max(1.0) as i64;
                    for signed in [cur + delta, cur - delta] {
                        let clamped = signed.clamp(*min, *max);
                        if clamped != cur {
                            let mut m: Map<String, Value> = base_map.clone();
                            m.insert(schema.key.clone(), json!(clamped));
                            out.push(Value::Object(m));
                            if out.len() >= 4 {
                                break;
                            }
                        }
                    }
                }
                ParamType::Float { min, max, .. } => {
                    let cur = param_f64(
                        base_params,
                        &schema.key,
                        schema.default_value.as_f64().unwrap_or(*min),
                        *min,
                        *max,
                    );
                    let delta = (cur * 0.15).abs().max(0.05);
                    for signed in [cur + delta, cur - delta] {
                        let clamped = signed.clamp(*min, *max);
                        if (clamped - cur).abs() > 1e-6 {
                            let mut m: Map<String, Value> = base_map.clone();
                            m.insert(schema.key.clone(), json!(clamped));
                            out.push(Value::Object(m));
                            if out.len() >= 4 {
                                break;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }
}

/// Deterministic, thread-safe registry of built-in and dynamically compiled `Strategy` implementations.
#[derive(Clone)]
pub struct StrategyRegistry {
    order: Vec<String>,
    map: HashMap<String, Arc<dyn Strategy>>,
}

impl Default for StrategyRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl StrategyRegistry {
    /// Construct a `StrategyRegistry` populated with all 8 native Rust reference strategies.
    pub fn with_defaults() -> Self {
        let mut reg = Self {
            order: Vec::new(),
            map: HashMap::new(),
        };
        reg.register(Arc::new(EtfVolManagedCorrRiskParity));
        reg.register(Arc::new(CryptoVolManagedTsmom));
        reg.register(Arc::new(DonchianAtrBreakout));
        reg.register(Arc::new(SmaCrossoverStrategy));
        reg.register(Arc::new(BollingerBreakoutStrategy));
        reg.register(Arc::new(RsiMeanReversionStrategy));
        reg.register(Arc::new(MacdEmaMomentumStrategy));
        reg.register(Arc::new(NatrPpoRegimeRouterStrategy));
        reg
    }

    /// Insert or replace a `Strategy` in the registry while preserving insertion order in `catalog()`.
    pub fn register(&mut self, strat: Arc<dyn Strategy>) {
        let id = strat.meta().id;
        if !self.map.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.map.insert(id, strat);
    }

    /// Return `StrategySpecMeta` for every registered strategy in deterministic registration order.
    pub fn catalog(&self) -> Vec<StrategySpecMeta> {
        self.order
            .iter()
            .filter_map(|id| self.map.get(id).map(|s| s.meta()))
            .collect()
    }

    /// Look up a registered `Strategy` by `id`.
    pub fn get(&self, id: &str) -> Option<Arc<dyn Strategy>> {
        self.map.get(id).cloned()
    }
}

// =========================================================================
// Reference Native Rust Strategy #1:
// Exact port of build-A-bot `candidates/etf20_cand_03_vol_managed_corr_risk_parity.py`
// =========================================================================

/// Cross-sectional multi-asset ETF strategy: correlation-penalized sector risk parity with sigmoid trend gating, vol-ratio throttle, and VIX damper (`etf20_cand_03`).
pub struct EtfVolManagedCorrRiskParity;

impl Strategy for EtfVolManagedCorrRiskParity {
    fn meta(&self) -> StrategySpecMeta {
        StrategySpecMeta {
            id: "etf_vol_managed_corr_risk_parity".to_string(),
            name: "Vol-Managed Corr Sector Risk Parity (etf20_cand_03)".to_string(),
            description: "Exact Rust port of build-A-bot etf20_cand_03: long-only correlation-penalized sector risk parity with sigmoid trend gating, vol-ratio throttling, and VIX stress damper.".to_string(),
            scope: StrategyScope::MultiAssetVault,
            reference_blueprint: "candidates/etf20_cand_03_vol_managed_corr_risk_parity.py (Trial #118)".to_string(),
            recommended_vaults: vec![
                "multi_asset_etf_daily_20y_v1".to_string(),
                "alpaca_multi_asset_15y_v1".to_string(),
                "global_sector_reit_daily_20y_v1".to_string(),
            ],
            allow_short: false,
            max_gross_leverage: 1.0,
            max_position_weight: 0.20,
            rebalance_cadence_bars: 10,
            feature_lookback_bars: 150,
            max_holding_bars: 63,
            default_friction: FrictionConfig {
                slippage_bps: 2.0,
                commission_bps: 0.5,
                spread_mult: 1.0,
                delay_bars: 0,
            },
            kill_criteria: KillCriteriaConfig::default(),
            param_schema: vec![
                ParamSchema {
                    key: "short_vol".to_string(),
                    label: "Short Vol Window".to_string(),
                    description: "Short realized-vol window for vol-ratio throttle".to_string(),
                    param_type: ParamType::Int { min: 5, max: 63, step: 1 },
                    default_value: json!(21),
                },
                ParamSchema {
                    key: "med_vol".to_string(),
                    label: "Med Vol / Corr Window".to_string(),
                    description: "Window for asset volatility and pairwise correlation".to_string(),
                    param_type: ParamType::Int { min: 15, max: 126, step: 1 },
                    default_value: json!(63),
                },
                ParamSchema {
                    key: "long_vol".to_string(),
                    label: "Long Vol Window".to_string(),
                    description: "Long baseline vol window".to_string(),
                    param_type: ParamType::Int { min: 30, max: 252, step: 1 },
                    default_value: json!(126),
                },
                ParamSchema {
                    key: "trend_win".to_string(),
                    label: "Trend Window".to_string(),
                    description: "Lookback for sigmoid trend gate".to_string(),
                    param_type: ParamType::Int { min: 20, max: 252, step: 1 },
                    default_value: json!(126),
                },
                ParamSchema {
                    key: "corr_penalty".to_string(),
                    label: "Corr Penalty".to_string(),
                    description: "Penalty weight on average positive pairwise correlation".to_string(),
                    param_type: ParamType::Float { min: 0.0, max: 3.0, step: 0.1 },
                    default_value: json!(1.0),
                },
                ParamSchema {
                    key: "vix_win".to_string(),
                    label: "VIX Z-Score Window".to_string(),
                    description: "Rolling window for VIX stress damper".to_string(),
                    param_type: ParamType::Int { min: 15, max: 126, step: 1 },
                    default_value: json!(63),
                },
            ],
        }
    }

    fn generate_panel_weights(&self, panel: &VaultPanel, params: &Value) -> Result<Vec<Vec<f64>>> {
        let short_vol = param_i64(params, "short_vol", 21, 2, 252) as usize;
        let med_vol = param_i64(params, "med_vol", 63, 2, 252) as usize;
        let long_vol = param_i64(params, "long_vol", 126, 2, 252) as usize;
        let trend_win = param_i64(params, "trend_win", 126, 2, 252) as usize;
        let vix_win = param_i64(params, "vix_win", 63, 2, 252) as usize;
        let corr_penalty = param_f64(params, "corr_penalty", 1.0, 0.0, 5.0);

        let n_dates = panel.dates_sec.len();
        let n_syms = panel.symbols.len();
        let mut w_mat = vec![vec![0.0f64; n_syms]; n_dates];
        if n_dates < 4 || n_syms == 0 {
            return Ok(w_mat);
        }

        // Log return matrix clipped to [-2, 2]
        let mut ret_mat = vec![vec![f64::NAN; n_syms]; n_dates];
        for t in 1..n_dates {
            for j in 0..n_syms {
                if panel.present[t][j] && panel.present[t - 1][j] {
                    let c_curr = panel.close[t][j];
                    let c_prev = panel.close[t - 1][j];
                    if c_curr.is_finite() && c_prev.is_finite() && c_curr > 1e-12 && c_prev > 1e-12
                    {
                        ret_mat[t][j] = (c_curr / c_prev).ln().clamp(-2.0, 2.0);
                    }
                }
            }
        }

        let warmup = long_vol.max(trend_win).max(vix_win) + 2;
        if n_dates <= warmup {
            return Ok(w_mat);
        }

        let min_short_cnt = short_vol.min(((short_vol * 4) / 5).max(2));
        let min_med_cnt = med_vol.min(((med_vol * 4) / 5).max(2));
        let min_long_cnt = long_vol.min(((long_vol * 4) / 5).max(2));
        let min_vix_cnt = vix_win.min(((vix_win * 4) / 5).max(2));
        let sqrt_trend_win = (trend_win as f64).sqrt();

        for t in warmup..n_dates {
            let mut active_cols = Vec::new();
            let mut v_s_act = Vec::new();
            let mut v_m_act = Vec::new();
            let mut v_l_act = Vec::new();

            for j in 0..n_syms {
                if !(panel.present[t][j] && panel.present[t - trend_win][j]) {
                    continue;
                }
                let c_t = panel.close[t][j];
                let c_lag = panel.close[t - trend_win][j];
                if !(c_t.is_finite() && c_lag.is_finite() && c_t > 1e-12 && c_lag > 1e-12) {
                    continue;
                }
                if panel.sectors[t][j].is_empty() {
                    continue;
                }

                let vs = col_window_std(&ret_mat, t + 1 - short_vol, t + 1, j, min_short_cnt);
                let vm = col_window_std(&ret_mat, t + 1 - med_vol, t + 1, j, min_med_cnt);
                let vl = col_window_std(&ret_mat, t + 1 - long_vol, t + 1, j, min_long_cnt);
                if let (Some(s), Some(m), Some(l)) = (vs, vm, vl) {
                    active_cols.push(j);
                    v_s_act.push(s);
                    v_m_act.push(m);
                    v_l_act.push(l);
                }
            }

            let n_active = active_cols.len();
            if n_active == 0 {
                continue;
            }

            // Pairwise correlation over med_vol window
            let corr = compute_pairwise_corr(&ret_mat, t + 1 - med_vol, t + 1, &active_cols);

            let mut u = vec![0.0f64; n_active];
            let mut v_med_eff = vec![0.0f64; n_active];
            for i in 0..n_active {
                let col_j = active_cols[i];
                let trend_raw = panel.close[t][col_j] / panel.close[t - trend_win][col_j] - 1.0;
                let trend_denom = (v_l_act[i] * sqrt_trend_win).max(1e-6);
                let trend_z = (trend_raw / trend_denom).clamp(-3.0, 3.0);
                let trend_gate = 0.3 + 0.7 / (1.0 + (-2.0 * trend_z).exp());

                let avg_pos_corr = if n_active > 1 {
                    let sum_pos: f64 = corr[i]
                        .iter()
                        .enumerate()
                        .filter(|&(k, _)| k != i)
                        .map(|(_, &c)| c.max(0.0))
                        .sum();
                    sum_pos / ((n_active - 1) as f64)
                } else {
                    0.0
                };

                v_med_eff[i] = v_m_act[i].max(0.002);
                u[i] = trend_gate / (v_med_eff[i] * (1.0 + corr_penalty * avg_pos_corr));
            }

            // Sector risk equalization: normalize intra-sector scores `p_s`, compute full quadratic
            // sector variance `p_s^T Sigma_s p_s`, and scale each sector inversely by `sigma_s`.
            let mut by_sector: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
            for (local_i, &col_j) in active_cols.iter().enumerate() {
                let sec = panel.sectors[t][col_j].as_str();
                by_sector.entry(sec).or_default().push(local_i);
            }

            let mut w_raw = vec![0.0f64; n_active];
            for idxs in by_sector.values() {
                let s_sum: f64 = idxs.iter().map(|&i| u[i]).sum();
                if !s_sum.is_finite() || s_sum <= 1e-15 {
                    continue;
                }
                let p_s: Vec<f64> = idxs.iter().map(|&i| u[i] / s_sum).collect();
                let mut var_s = 0.0;
                for (a_pos, &ia) in idxs.iter().enumerate() {
                    for (b_pos, &ib) in idxs.iter().enumerate() {
                        var_s += p_s[a_pos] * p_s[b_pos] * v_med_eff[ia] * v_med_eff[ib] * corr[ia][ib];
                    }
                }
                let sigma_s = var_s.max(0.0).sqrt().max(0.002);
                for (a_pos, &ia) in idxs.iter().enumerate() {
                    w_raw[ia] = (1.0 / sigma_s) * p_s[a_pos];
                }
            }

            let raw_sum: f64 = w_raw.iter().sum();
            if !raw_sum.is_finite() || raw_sum <= 1e-15 {
                continue;
            }
            let w_norm: Vec<f64> = w_raw.iter().map(|&x| x / raw_sum).collect();

            // Global vol throttle
            let mean_v_long = v_l_act.iter().sum::<f64>() / (n_active as f64);
            let mean_v_short = v_s_act.iter().sum::<f64>() / (n_active as f64);
            let vol_throttle = if mean_v_long.is_finite() && mean_v_short.is_finite() {
                (mean_v_long / mean_v_short.max(1e-4)).clamp(0.30, 1.0)
            } else {
                0.30
            };

            // Causal VIX stress damper
            let vix_t = panel.vix[t];
            let vix_z = if vix_t.is_finite() {
                let mut valid = Vec::with_capacity(vix_win);
                for &v_tau in &panel.vix[(t + 1 - vix_win)..=t] {
                    if v_tau.is_finite() {
                        valid.push(v_tau);
                    }
                }
                if valid.len() >= min_vix_cnt {
                    let mean = valid.iter().sum::<f64>() / (valid.len() as f64);
                    let sq: f64 = valid.iter().map(|&x| (x - mean).powi(2)).sum();
                    let sd = (sq / ((valid.len() - 1) as f64)).sqrt();
                    if sd.is_finite() && sd > 1e-8 {
                        ((vix_t - mean) / sd).clamp(-10.0, 10.0)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let vix_damper = (-0.25 * vix_z.max(0.0)).exp();

            let scale = vol_throttle * vix_damper;
            let mut w_final: Vec<f64> = w_norm
                .iter()
                .map(|&w| {
                    let v = w * scale;
                    if v.is_finite() {
                        v.clamp(0.0, 0.20)
                    } else {
                        0.0
                    }
                })
                .collect();

            let total_w: f64 = w_final.iter().sum();
            if total_w > 1.0 {
                let norm = (1.0 - 1e-12) / total_w;
                for v in &mut w_final {
                    *v *= norm;
                }
            }

            for (local_i, &col_j) in active_cols.iter().enumerate() {
                w_mat[t][col_j] = w_final[local_i].clamp(0.0, 0.20);
            }
        }

        Ok(w_mat)
    }
}

/// Compute Bessel-corrected sample standard deviation for column `col` over `ret_mat[start..end]`, requiring at least `min_count` finite rows.
fn col_window_std(
    ret_mat: &[Vec<f64>],
    start: usize,
    end: usize,
    col: usize,
    min_count: usize,
) -> Option<f64> {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for row in &ret_mat[start..end] {
        let v = row[col];
        if v.is_finite() {
            sum += v;
            cnt += 1;
        }
    }
    if cnt < min_count.max(2) {
        return None;
    }
    let mean = sum / (cnt as f64);
    let mut sq = 0.0;
    for row in &ret_mat[start..end] {
        let v = row[col];
        if v.is_finite() {
            let d = v - mean;
            sq += d * d;
        }
    }
    let sd = (sq / ((cnt - 1) as f64)).sqrt();
    if sd.is_finite() {
        Some(sd)
    } else {
        None
    }
}

/// Compute symmetric pairwise Pearson correlation matrix across `active_cols` over `ret_mat[start..end]` (defaulting sparse pairs to `0.0`).
fn compute_pairwise_corr(
    ret_mat: &[Vec<f64>],
    start: usize,
    end: usize,
    active_cols: &[usize],
) -> Vec<Vec<f64>> {
    let n_cols = active_cols.len();
    let n_rows = end - start;
    let mut corr = vec![vec![0.0f64; n_cols]; n_cols];
    for (i, row) in corr.iter_mut().enumerate().take(n_cols) {
        row[i] = 1.0;
    }
    if n_cols <= 1 || n_rows < 2 {
        return corr;
    }

    let min_common = (n_rows / 3).max(5);
    for i in 0..n_cols {
        let ci = active_cols[i];
        for j in (i + 1)..n_cols {
            let cj = active_cols[j];
            let mut sum_x = 0.0;
            let mut sum_y = 0.0;
            let mut cnt = 0usize;
            for row in &ret_mat[start..end] {
                let x = row[ci];
                let y = row[cj];
                if x.is_finite() && y.is_finite() {
                    sum_x += x;
                    sum_y += y;
                    cnt += 1;
                }
            }
            if cnt < min_common {
                continue;
            }
            let mx = sum_x / (cnt as f64);
            let my = sum_y / (cnt as f64);
            let mut sxx = 0.0;
            let mut syy = 0.0;
            let mut sxy = 0.0;
            for row in &ret_mat[start..end] {
                let x = row[ci];
                let y = row[cj];
                if x.is_finite() && y.is_finite() {
                    let dx = x - mx;
                    let dy = y - my;
                    sxx += dx * dx;
                    syy += dy * dy;
                    sxy += dx * dy;
                }
            }
            let denom = (sxx * syy).sqrt();
            if denom > 1e-12 {
                let val = (sxy / denom).clamp(-1.0, 1.0);
                corr[i][j] = val;
                corr[j][i] = val;
            }
        }
    }
    corr
}

// =========================================================================
// Reference Native Rust Strategy #2:
// Exact port of build-A-bot `candidates/cry_cand_03_vol_managed_crypto_tsmom.py`
// =========================================================================

/// Cross-sectional spot crypto time-series momentum strategy with 14/30/90d vol-normalized horizons, perp funding overheat brake, and `18%` portfolio vol cap (`cry_cand_03`).
pub struct CryptoVolManagedTsmom;

impl Strategy for CryptoVolManagedTsmom {
    fn meta(&self) -> StrategySpecMeta {
        StrategySpecMeta {
            id: "crypto_vol_managed_tsmom".to_string(),
            name: "Vol-Managed Spot Crypto TSMOM (cry_cand_03)".to_string(),
            description: "Exact Rust port of build-A-bot cry_cand_03: long-only multi-horizon (14/30/90d) vol-scaled TSMOM with funding-rate overheating brake and portfolio vol cap.".to_string(),
            scope: StrategyScope::MultiAssetVault,
            reference_blueprint: "candidates/cry_cand_03_vol_managed_crypto_tsmom.py (Trial #248)".to_string(),
            recommended_vaults: vec![
                "crypto_perp_daily_6y_v1".to_string(),
                "multi_asset_etf_daily_20y_v1".to_string(),
            ],
            allow_short: false,
            max_gross_leverage: 1.0,
            max_position_weight: 0.20,
            rebalance_cadence_bars: 1,
            feature_lookback_bars: 100,
            max_holding_bars: 63,
            default_friction: FrictionConfig {
                slippage_bps: 8.0,
                commission_bps: 4.0,
                spread_mult: 1.0,
                delay_bars: 0,
            },
            kill_criteria: KillCriteriaConfig::default(),
            param_schema: vec![
                ParamSchema {
                    key: "fast_win".to_string(),
                    label: "Fast Window".to_string(),
                    description: "Fast trend lookback (days)".to_string(),
                    param_type: ParamType::Int { min: 5, max: 45, step: 1 },
                    default_value: json!(14),
                },
                ParamSchema {
                    key: "med_win".to_string(),
                    label: "Medium Window".to_string(),
                    description: "Medium trend lookback (days)".to_string(),
                    param_type: ParamType::Int { min: 15, max: 90, step: 1 },
                    default_value: json!(30),
                },
                ParamSchema {
                    key: "slow_win".to_string(),
                    label: "Slow Window".to_string(),
                    description: "Slow trend lookback (days)".to_string(),
                    param_type: ParamType::Int { min: 40, max: 200, step: 1 },
                    default_value: json!(90),
                },
                ParamSchema {
                    key: "vol_win".to_string(),
                    label: "Vol Window".to_string(),
                    description: "Rolling realized volatility window".to_string(),
                    param_type: ParamType::Int { min: 14, max: 90, step: 1 },
                    default_value: json!(30),
                },
                ParamSchema {
                    key: "funding_brake_ann".to_string(),
                    label: "Funding Brake (Ann)".to_string(),
                    description: "Annualized funding overheat damping threshold".to_string(),
                    param_type: ParamType::Float { min: 0.10, max: 1.50, step: 0.05 },
                    default_value: json!(0.45),
                },
                ParamSchema {
                    key: "rebal_cadence".to_string(),
                    label: "Rebalance Cadence".to_string(),
                    description: "Days between signal recalculations".to_string(),
                    param_type: ParamType::Int { min: 1, max: 20, step: 1 },
                    default_value: json!(5),
                },
            ],
        }
    }

    fn generate_panel_weights(&self, panel: &VaultPanel, params: &Value) -> Result<Vec<Vec<f64>>> {
        let fast_w = param_i64(params, "fast_win", 14, 5, 100) as usize;
        let med_w = (param_i64(params, "med_win", 30, 10, 150) as usize).max(fast_w + 5);
        let slow_w = (param_i64(params, "slow_win", 90, 20, 250) as usize).max(med_w + 10);
        let vol_win = param_i64(params, "vol_win", 30, 14, 120) as usize;
        let fund_brake = param_f64(params, "funding_brake_ann", 0.45, 0.05, 2.0);
        let cadence = param_i64(params, "rebal_cadence", 5, 1, 30) as usize;

        let t_len = panel.dates_sec.len();
        let n_len = panel.symbols.len();
        let mut weights = vec![vec![0.0f64; n_len]; t_len];
        let warmup = slow_w.max(vol_win) + 5;
        if t_len <= warmup || n_len < 2 {
            return Ok(weights);
        }

        // Restrict allocations strictly to spot legs (`is_perp < 0.5`), reading perpetual columns only for funding-rate overheat signals.
        let spot_idxs: Vec<usize> = (0..n_len).filter(|&i| panel.is_perp[i] < 0.5).collect();
        if spot_idxs.is_empty() {
            return Ok(weights);
        }

        let mut log_ret = vec![vec![0.0f64; n_len]; t_len];
        for t in 1..t_len {
            for j in 0..n_len {
                let c1 = panel.close[t][j].max(1e-12);
                let c0 = panel.close[t - 1][j].max(1e-12);
                if c1.is_finite() && c0.is_finite() {
                    log_ret[t][j] = (c1 / c0).ln();
                }
            }
        }

        let ann = panel.periods_per_year;
        let ann_sqrt = ann.sqrt();
        let mut prev_w = vec![0.0f64; n_len];

        for t in warmup..t_len {
            if !(t - warmup).is_multiple_of(cadence) {
                weights[t] = prev_w.clone();
                continue;
            }

            let m = spot_idxs.len();
            let mut vols = vec![0.85f64; m];
            let mut raw = vec![0.0f64; m];

            for (lk, &si) in spot_idxs.iter().enumerate() {
                let sum: f64 = log_ret[(t + 1 - vol_win)..=t]
                    .iter()
                    .map(|row| row[si])
                    .sum();
                let mean = sum / (vol_win as f64);
                let sq: f64 = log_ret[(t + 1 - vol_win)..=t]
                    .iter()
                    .map(|row| {
                        let d = row[si] - mean;
                        d * d
                    })
                    .sum();
                let sd = (sq / ((vol_win - 1) as f64)).sqrt() * ann_sqrt;
                let vol = if sd.is_finite() && sd > 0.15 { sd } else { 0.85 };
                vols[lk] = vol;

                let c_t = panel.close[t][si];
                let r_fast = (c_t / panel.close[t - fast_w][si]).ln()
                    / (vol * ((fast_w as f64) / ann).sqrt());
                let r_med =
                    (c_t / panel.close[t - med_w][si]).ln() / (vol * ((med_w as f64) / ann).sqrt());
                let r_slow = (c_t / panel.close[t - slow_w][si]).ln()
                    / (vol * ((slow_w as f64) / ann).sqrt());
                let t_sig = 0.25 * r_fast.tanh() + 0.35 * r_med.tanh() + 0.40 * r_slow.tanh();

                let pos_sig = t_sig.max(0.0);
                let f_over = (panel.funding_7d_ann[t][si] - fund_brake).max(0.0);
                let overheat_brake = 1.0 / (1.0 + 3.0 * f_over);
                raw[lk] = pos_sig * overheat_brake * (0.20 / vol) / (m as f64);
            }

            // Blend `35%` diagonal (zero-correlation) variance with `65%` unit-correlation variance to estimate
            // stressed crypto portfolio volatility (`est_corr_vol`) and scale down whenever it exceeds `18%` annualized.
            let port_vol_sq: f64 = raw
                .iter()
                .zip(vols.iter())
                .map(|(&r, &v)| (r * v).powi(2))
                .sum();
            let sum_rv: f64 = raw.iter().zip(vols.iter()).map(|(&r, &v)| r * v).sum();
            let est_corr_vol = (0.35 * port_vol_sq + 0.65 * sum_rv * sum_rv)
                .max(1e-10)
                .sqrt();
            if est_corr_vol > 0.18 {
                let s = 0.18 / est_corr_vol;
                for r in &mut raw {
                    *r *= s;
                }
            }

            let gross: f64 = raw.iter().sum();
            if gross > 1.0 {
                for r in &mut raw {
                    *r /= gross;
                }
            }

            let mut w = vec![0.0f64; n_len];
            for (lk, &si) in spot_idxs.iter().enumerate() {
                w[si] = raw[lk];
            }
            weights[t] = w.clone();
            prev_w = w;
        }

        Ok(weights)
    }
}

// =========================================================================
// Native Rust Single-Symbol Strategy #3:
// Causal Donchian Channel Breakout + ATR Trailing Stop
// =========================================================================

/// Causal single-symbol Donchian high/low channel breakout strategy with Wilder ATR trailing stop protection.
pub struct DonchianAtrBreakout;

impl Strategy for DonchianAtrBreakout {
    fn meta(&self) -> StrategySpecMeta {
        StrategySpecMeta {
            id: "donchian_atr_breakout".to_string(),
            name: "Donchian Breakout + ATR Stop (Single Symbol)".to_string(),
            description: "Strictly causal single-symbol Donchian high/low breakout with Wilder ATR trailing stop; works on any vault, symbol, and resampled timeframe.".to_string(),
            scope: StrategyScope::SingleSymbol,
            reference_blueprint: "Native Pyrite Single-Symbol Falsification Baseline".to_string(),
            recommended_vaults: vec![
                "multi_asset_etf_daily_20y_v1".to_string(),
                "crypto_perp_daily_6y_v1".to_string(),
                "g10_fx_daily_20y_v1".to_string(),
                "intraday_equities_5m".to_string(),
            ],
            allow_short: true,
            max_gross_leverage: 1.0,
            max_position_weight: 1.0,
            rebalance_cadence_bars: 1,
            feature_lookback_bars: 60,
            max_holding_bars: 20,
            default_friction: FrictionConfig {
                slippage_bps: 3.0,
                commission_bps: 1.0,
                spread_mult: 1.0,
                delay_bars: 0,
            },
            kill_criteria: KillCriteriaConfig::default(),
            param_schema: vec![
                ParamSchema {
                    key: "entry_lookback".to_string(),
                    label: "Entry Lookback".to_string(),
                    description: "Prior bars for breakout channel high/low".to_string(),
                    param_type: ParamType::Int { min: 5, max: 120, step: 1 },
                    default_value: json!(20),
                },
                ParamSchema {
                    key: "exit_lookback".to_string(),
                    label: "Exit Lookback".to_string(),
                    description: "Prior bars for channel exit".to_string(),
                    param_type: ParamType::Int { min: 3, max: 60, step: 1 },
                    default_value: json!(10),
                },
                ParamSchema {
                    key: "atr_period".to_string(),
                    label: "ATR Period".to_string(),
                    description: "Wilder ATR lookback for stop distance".to_string(),
                    param_type: ParamType::Int { min: 5, max: 50, step: 1 },
                    default_value: json!(14),
                },
                ParamSchema {
                    key: "atr_stop_mult".to_string(),
                    label: "ATR Stop Mult".to_string(),
                    description: "Trailing stop distance in ATR multiples".to_string(),
                    param_type: ParamType::Float { min: 1.0, max: 6.0, step: 0.25 },
                    default_value: json!(2.5),
                },
                ParamSchema {
                    key: "allow_short".to_string(),
                    label: "Allow Short".to_string(),
                    description: "Enable symmetric short breakdown entries".to_string(),
                    param_type: ParamType::Bool,
                    default_value: json!(false),
                },
            ],
        }
    }

    fn generate_panel_weights(&self, panel: &VaultPanel, _params: &Value) -> Result<Vec<Vec<f64>>> {
        Ok(vec![vec![0.0; panel.symbols.len()]; panel.dates_sec.len()])
    }

    fn generate_symbol_weights(&self, bars: &[OhlcvBar], params: &Value) -> Result<Vec<f64>> {
        let entry_lb = param_i64(params, "entry_lookback", 20, 5, 120) as usize;
        let exit_lb = param_i64(params, "exit_lookback", 10, 3, 60) as usize;
        let atr_p = param_i64(params, "atr_period", 14, 5, 50) as usize;
        let atr_mult = param_f64(params, "atr_stop_mult", 2.5, 1.0, 6.0);
        let allow_short = params
            .get("allow_short")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let n = bars.len();
        let mut weights = vec![0.0f64; n];
        let warmup = entry_lb.max(exit_lb).max(atr_p) + 1;
        if n <= warmup {
            return Ok(weights);
        }

        let atr = compute_wilder_atr(bars, atr_p);
        let mut pos = 0.0f64;
        let mut stop_price = 0.0f64;

        for t in warmup..n {
            let cur_atr = atr[t].unwrap_or(0.0);
            // Exclude bar `t` from the channel window (`bars[t - lb .. t]`) so `close[t] > prev_high` is a genuine causal breakout.
            let prev_high = bars[t - entry_lb..t]
                .iter()
                .map(|b| b.high)
                .fold(f64::NEG_INFINITY, f64::max);
            let prev_low = bars[t - entry_lb..t]
                .iter()
                .map(|b| b.low)
                .fold(f64::INFINITY, f64::min);
            let exit_low = bars[t - exit_lb..t]
                .iter()
                .map(|b| b.low)
                .fold(f64::INFINITY, f64::min);
            let exit_high = bars[t - exit_lb..t]
                .iter()
                .map(|b| b.high)
                .fold(f64::NEG_INFINITY, f64::max);

            let c = bars[t].close;
            if pos > 0.0 {
                stop_price = stop_price.max(c - atr_mult * cur_atr);
                if c < exit_low || c < stop_price {
                    pos = 0.0;
                }
            } else if pos < 0.0 {
                stop_price = stop_price.min(c + atr_mult * cur_atr);
                if c > exit_high || c > stop_price {
                    pos = 0.0;
                }
            }

            if pos == 0.0 {
                if c > prev_high {
                    pos = 1.0;
                    stop_price = c - atr_mult * cur_atr;
                } else if allow_short && c < prev_low {
                    pos = -1.0;
                    stop_price = c + atr_mult * cur_atr;
                }
            }

            weights[t] = pos;
        }
        Ok(weights)
    }
}

// =========================================================================
// Shared Causal Indicator Helpers for build-A-bot Concrete Strategies
// =========================================================================

/// Compute strictly causal Wilder-smoothed RSI (`0..=100`) over `closes`, returning `None` for indices `< period`.
fn compute_wilder_rsi_series(closes: &[f64], period: usize) -> Vec<Option<f64>> {
    let n = closes.len();
    let mut out = vec![None; n];
    if period == 0 || n <= period {
        return out;
    }
    let mut avg_gain = 0.0;
    let mut avg_loss = 0.0;
    for i in 1..=period {
        let diff = closes[i] - closes[i - 1];
        if diff > 0.0 {
            avg_gain += diff;
        } else {
            avg_loss += -diff;
        }
    }
    avg_gain /= period as f64;
    avg_loss /= period as f64;
    let rsi_from = |g: f64, l: f64| -> f64 {
        if l <= 1e-12 {
            if g <= 1e-12 {
                50.0
            } else {
                100.0
            }
        } else {
            100.0 - 100.0 / (1.0 + g / l)
        }
    };
    out[period] = Some(rsi_from(avg_gain, avg_loss));
    let p_f = period as f64;
    for i in (period + 1)..n {
        let diff = closes[i] - closes[i - 1];
        let gain = diff.max(0.0);
        let loss = (-diff).max(0.0);
        avg_gain = (avg_gain * (p_f - 1.0) + gain) / p_f;
        avg_loss = (avg_loss * (p_f - 1.0) + loss) / p_f;
        out[i] = Some(rsi_from(avg_gain, avg_loss));
    }
    out
}

/// Tuple alias `(upper_band, middle_sma, lower_band)` returned by `compute_bbands_series`.
type BandTriple = (Vec<Option<f64>>, Vec<Option<f64>>, Vec<Option<f64>>);

/// Compute causal Bollinger Bands (`SMA +/- std_mult * pop_stdev`) over `closes`, matching TA-Lib `BBANDS` population-stdev (`1 / period`) convention.
fn compute_bbands_series(
    closes: &[f64],
    period: usize,
    std_mult: f64,
) -> BandTriple {
    let n = closes.len();
    let mut upper = vec![None; n];
    let mut middle = vec![None; n];
    let mut lower = vec![None; n];
    if period < 2 || n < period {
        return (upper, middle, lower);
    }
    for i in (period - 1)..n {
        let slice = &closes[i + 1 - period..=i];
        let mean = slice.iter().sum::<f64>() / (period as f64);
        let var = slice.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (period as f64);
        let sd = var.max(0.0).sqrt();
        middle[i] = Some(mean);
        upper[i] = Some(mean + std_mult * sd);
        lower[i] = Some(mean - std_mult * sd);
    }
    (upper, middle, lower)
}

/// Compute causal `(macd_line, signal_line)` from `EMA(fast) - EMA(slow)` and an `EMA(signal)` smoothed over defined MACD points.
fn compute_macd_series(
    closes: &[f64],
    fast: usize,
    slow: usize,
    signal: usize,
) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
    let n = closes.len();
    let ema_fast = compute_ema_series(closes, fast);
    let ema_slow = compute_ema_series(closes, slow);
    let mut macd = vec![None; n];
    let mut valid_indices = Vec::new();
    let mut valid_vals = Vec::new();
    // Compact non-`None` MACD differences first so `compute_ema_series` seeds cleanly after `slow` warms up,
    // then scatter the smoothed signal values back to their original bar indices.
    for i in 0..n {
        if let (Some(f), Some(s)) = (ema_fast[i], ema_slow[i]) {
            let v = f - s;
            macd[i] = Some(v);
            valid_indices.push(i);
            valid_vals.push(v);
        }
    }
    let sig_compact = compute_ema_series(&valid_vals, signal);
    let mut sig_line = vec![None; n];
    for (k, &orig_idx) in valid_indices.iter().enumerate() {
        sig_line[orig_idx] = sig_compact[k];
    }
    (macd, sig_line)
}

/// Compute the causal empirical CDF percentile rank (`(0, 1]`) of the final finite sample within `slice`, requiring `>= min_samples` finite points.
fn trailing_pctile_rank(slice: &[Option<f64>], min_samples: usize) -> Option<f64> {
    let finite: Vec<f64> = slice
        .iter()
        .filter_map(|v| v.filter(|x| x.is_finite()))
        .collect();
    if finite.len() < min_samples || finite.is_empty() {
        return None;
    }
    let current = *finite.last()?;
    let le_count = finite.iter().filter(|&&x| x <= current).count();
    Some((le_count as f64) / (finite.len() as f64))
}

/// Default list of recommended cross-asset vaults shared by all single-symbol reference strategies.
fn common_single_symbol_vaults() -> Vec<String> {
    vec![
        "multi_asset_etf_daily_20y_v1".to_string(),
        "crypto_perp_daily_6y_v1".to_string(),
        "g10_fx_daily_20y_v1".to_string(),
        "intraday_equities_5m".to_string(),
    ]
}

// =========================================================================
// Concrete Strategy #4: build-A-bot `sma_crossover.py`
// =========================================================================

/// Causal Rust port of `build-A-bot` `SMACrossoverStrategy` (fast/slow SMA crossover with Wilder ATR trailing stop).
pub struct SmaCrossoverStrategy;

impl Strategy for SmaCrossoverStrategy {
    fn meta(&self) -> StrategySpecMeta {
        StrategySpecMeta {
            id: "sma_crossover".to_string(),
            name: "SMA Dual Crossover (build-A-bot)".to_string(),
            description: "Port of build-A-bot SMACrossoverStrategy: dual SMA crossover entries with Wilder ATR trailing stop protection.".to_string(),
            scope: StrategyScope::SingleSymbol,
            reference_blueprint: "src/strategies/concrete_strategies/sma_crossover.py".to_string(),
            recommended_vaults: common_single_symbol_vaults(),
            allow_short: true,
            max_gross_leverage: 1.0,
            max_position_weight: 1.0,
            rebalance_cadence_bars: 1,
            feature_lookback_bars: 65,
            max_holding_bars: 30,
            default_friction: FrictionConfig {
                slippage_bps: 3.0,
                commission_bps: 1.0,
                spread_mult: 1.0,
                delay_bars: 0,
            },
            kill_criteria: KillCriteriaConfig::default(),
            param_schema: vec![
                ParamSchema {
                    key: "fast_period".to_string(),
                    label: "Fast SMA Period".to_string(),
                    description: "Fast simple moving average lookback".to_string(),
                    param_type: ParamType::Int { min: 3, max: 100, step: 1 },
                    default_value: json!(20),
                },
                ParamSchema {
                    key: "slow_period".to_string(),
                    label: "Slow SMA Period".to_string(),
                    description: "Slow simple moving average lookback".to_string(),
                    param_type: ParamType::Int { min: 10, max: 250, step: 1 },
                    default_value: json!(50),
                },
                ParamSchema {
                    key: "atr_period".to_string(),
                    label: "ATR Period".to_string(),
                    description: "Wilder ATR period for trailing stop".to_string(),
                    param_type: ParamType::Int { min: 5, max: 50, step: 1 },
                    default_value: json!(14),
                },
                ParamSchema {
                    key: "atr_stop_mult".to_string(),
                    label: "ATR Stop Mult".to_string(),
                    description: "Trailing stop distance in ATR multiples".to_string(),
                    param_type: ParamType::Float { min: 1.0, max: 6.0, step: 0.25 },
                    default_value: json!(2.5),
                },
                ParamSchema {
                    key: "allow_short".to_string(),
                    label: "Allow Short".to_string(),
                    description: "Enable short positions on bearish crossover".to_string(),
                    param_type: ParamType::Bool,
                    default_value: json!(false),
                },
            ],
        }
    }

    fn generate_panel_weights(&self, panel: &VaultPanel, _params: &Value) -> Result<Vec<Vec<f64>>> {
        Ok(vec![vec![0.0; panel.symbols.len()]; panel.dates_sec.len()])
    }

    fn generate_symbol_weights(&self, bars: &[OhlcvBar], params: &Value) -> Result<Vec<f64>> {
        let fast_p = param_i64(params, "fast_period", 20, 3, 150) as usize;
        let slow_p = (param_i64(params, "slow_period", 50, 10, 300) as usize).max(fast_p + 2);
        let atr_p = param_i64(params, "atr_period", 14, 5, 60) as usize;
        let atr_mult = param_f64(params, "atr_stop_mult", 2.5, 0.5, 8.0);
        let allow_short = params
            .get("allow_short")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let n = bars.len();
        let mut weights = vec![0.0f64; n];
        let warmup = slow_p.max(atr_p) + 2;
        if n <= warmup {
            return Ok(weights);
        }

        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let fast_sma = compute_sma_series(&closes, fast_p);
        let slow_sma = compute_sma_series(&closes, slow_p);
        let atr = compute_wilder_atr(bars, atr_p);

        let mut pos = 0.0f64;
        let mut stop_price = 0.0f64;
        for t in warmup..n {
            let (Some(pf), Some(cf), Some(ps), Some(cs), Some(cur_atr)) = (
                fast_sma[t - 1],
                fast_sma[t],
                slow_sma[t - 1],
                slow_sma[t],
                atr[t],
            ) else {
                weights[t] = pos;
                continue;
            };
            let c = closes[t];
            let bull_cross = pf <= ps && cf > cs;
            let bear_cross = pf >= ps && cf < cs;

            if pos > 0.0 {
                stop_price = stop_price.max(c - atr_mult * cur_atr);
                if bear_cross || c < stop_price {
                    pos = 0.0;
                }
            } else if pos < 0.0 {
                stop_price = stop_price.min(c + atr_mult * cur_atr);
                if bull_cross || c > stop_price {
                    pos = 0.0;
                }
            }

            if pos == 0.0 {
                if bull_cross {
                    pos = 1.0;
                    stop_price = c - atr_mult * cur_atr;
                } else if allow_short && bear_cross {
                    pos = -1.0;
                    stop_price = c + atr_mult * cur_atr;
                }
            }

            weights[t] = pos;
        }
        Ok(weights)
    }
}

// =========================================================================
// Concrete Strategy #5: build-A-bot `bollinger_breakout.py`
// =========================================================================

/// Causal Rust port of `build-A-bot` `BollingerBreakoutStrategy` (upper/lower band breakouts with middle-band and ATR stop exits).
pub struct BollingerBreakoutStrategy;

impl Strategy for BollingerBreakoutStrategy {
    fn meta(&self) -> StrategySpecMeta {
        StrategySpecMeta {
            id: "bollinger_breakout".to_string(),
            name: "Bollinger Band Breakout (build-A-bot)".to_string(),
            description: "Port of build-A-bot BollingerBreakoutStrategy: upper/lower band breakout entries with middle-band & ATR trailing stop exits.".to_string(),
            scope: StrategyScope::SingleSymbol,
            reference_blueprint: "src/strategies/concrete_strategies/bollinger_breakout.py".to_string(),
            recommended_vaults: common_single_symbol_vaults(),
            allow_short: true,
            max_gross_leverage: 1.0,
            max_position_weight: 1.0,
            rebalance_cadence_bars: 1,
            feature_lookback_bars: 40,
            max_holding_bars: 25,
            default_friction: FrictionConfig {
                slippage_bps: 3.0,
                commission_bps: 1.0,
                spread_mult: 1.0,
                delay_bars: 0,
            },
            kill_criteria: KillCriteriaConfig::default(),
            param_schema: vec![
                ParamSchema {
                    key: "bb_period".to_string(),
                    label: "BB Period".to_string(),
                    description: "Bollinger Bands lookback period".to_string(),
                    param_type: ParamType::Int { min: 5, max: 100, step: 1 },
                    default_value: json!(20),
                },
                ParamSchema {
                    key: "bb_std".to_string(),
                    label: "BB Std Mult".to_string(),
                    description: "Standard deviation multiplier for bands".to_string(),
                    param_type: ParamType::Float { min: 1.0, max: 4.0, step: 0.1 },
                    default_value: json!(2.0),
                },
                ParamSchema {
                    key: "atr_period".to_string(),
                    label: "ATR Period".to_string(),
                    description: "Wilder ATR period for trailing stop".to_string(),
                    param_type: ParamType::Int { min: 5, max: 50, step: 1 },
                    default_value: json!(14),
                },
                ParamSchema {
                    key: "atr_stop_mult".to_string(),
                    label: "ATR Stop Mult".to_string(),
                    description: "Trailing stop distance in ATR multiples".to_string(),
                    param_type: ParamType::Float { min: 1.0, max: 6.0, step: 0.25 },
                    default_value: json!(2.5),
                },
                ParamSchema {
                    key: "allow_short".to_string(),
                    label: "Allow Short".to_string(),
                    description: "Enable lower-band short breakdown entries".to_string(),
                    param_type: ParamType::Bool,
                    default_value: json!(false),
                },
            ],
        }
    }

    fn generate_panel_weights(&self, panel: &VaultPanel, _params: &Value) -> Result<Vec<Vec<f64>>> {
        Ok(vec![vec![0.0; panel.symbols.len()]; panel.dates_sec.len()])
    }

    fn generate_symbol_weights(&self, bars: &[OhlcvBar], params: &Value) -> Result<Vec<f64>> {
        let bb_p = param_i64(params, "bb_period", 20, 5, 150) as usize;
        let bb_std = param_f64(params, "bb_std", 2.0, 0.5, 5.0);
        let atr_p = param_i64(params, "atr_period", 14, 5, 60) as usize;
        let atr_mult = param_f64(params, "atr_stop_mult", 2.5, 0.5, 8.0);
        let allow_short = params
            .get("allow_short")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let n = bars.len();
        let mut weights = vec![0.0f64; n];
        let warmup = bb_p.max(atr_p) + 2;
        if n <= warmup {
            return Ok(weights);
        }

        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let (upper, middle, lower) = compute_bbands_series(&closes, bb_p, bb_std);
        let atr = compute_wilder_atr(bars, atr_p);

        let mut pos = 0.0f64;
        let mut stop_price = 0.0f64;
        for t in warmup..n {
            let (Some(pu), Some(cu), Some(cm), Some(pl), Some(cl), Some(cur_atr)) = (
                upper[t - 1],
                upper[t],
                middle[t],
                lower[t - 1],
                lower[t],
                atr[t],
            ) else {
                weights[t] = pos;
                continue;
            };
            let pc = closes[t - 1];
            let c = closes[t];
            let long_entry = pc <= pu && c > cu;
            let short_entry = pc >= pl && c < cl;

            if pos > 0.0 {
                stop_price = stop_price.max(c - atr_mult * cur_atr);
                if c < cm || c < stop_price {
                    pos = 0.0;
                }
            } else if pos < 0.0 {
                stop_price = stop_price.min(c + atr_mult * cur_atr);
                if c > cm || c > stop_price {
                    pos = 0.0;
                }
            }

            if pos == 0.0 {
                if long_entry {
                    pos = 1.0;
                    stop_price = c - atr_mult * cur_atr;
                } else if allow_short && short_entry {
                    pos = -1.0;
                    stop_price = c + atr_mult * cur_atr;
                }
            }

            weights[t] = pos;
        }
        Ok(weights)
    }
}

// =========================================================================
// Concrete Strategy #6: build-A-bot `rsi_mean_reversion.py`
// =========================================================================

/// Causal Rust port of `build-A-bot` `RSIMeanReversionStrategy` (oversold/overbought recovery crosses with `RSI 50` and ATR stop exits).
pub struct RsiMeanReversionStrategy;

impl Strategy for RsiMeanReversionStrategy {
    fn meta(&self) -> StrategySpecMeta {
        StrategySpecMeta {
            id: "rsi_mean_reversion".to_string(),
            name: "RSI Mean-Reversion (build-A-bot)".to_string(),
            description: "Port of build-A-bot RSIMeanReversionStrategy: recovery crosses back from oversold/overbought thresholds with mid-RSI and ATR stop exits.".to_string(),
            scope: StrategyScope::SingleSymbol,
            reference_blueprint: "src/strategies/concrete_strategies/rsi_mean_reversion.py".to_string(),
            recommended_vaults: common_single_symbol_vaults(),
            allow_short: true,
            max_gross_leverage: 1.0,
            max_position_weight: 1.0,
            rebalance_cadence_bars: 1,
            feature_lookback_bars: 30,
            max_holding_bars: 15,
            default_friction: FrictionConfig {
                slippage_bps: 3.0,
                commission_bps: 1.0,
                spread_mult: 1.0,
                delay_bars: 0,
            },
            kill_criteria: KillCriteriaConfig::default(),
            param_schema: vec![
                ParamSchema {
                    key: "rsi_period".to_string(),
                    label: "RSI Period".to_string(),
                    description: "Wilder RSI lookback".to_string(),
                    param_type: ParamType::Int { min: 4, max: 50, step: 1 },
                    default_value: json!(14),
                },
                ParamSchema {
                    key: "oversold".to_string(),
                    label: "Oversold Threshold".to_string(),
                    description: "Long recovery cross boundary".to_string(),
                    param_type: ParamType::Float { min: 10.0, max: 45.0, step: 1.0 },
                    default_value: json!(30.0),
                },
                ParamSchema {
                    key: "overbought".to_string(),
                    label: "Overbought Threshold".to_string(),
                    description: "Short recovery cross boundary".to_string(),
                    param_type: ParamType::Float { min: 55.0, max: 90.0, step: 1.0 },
                    default_value: json!(70.0),
                },
                ParamSchema {
                    key: "atr_period".to_string(),
                    label: "ATR Period".to_string(),
                    description: "Wilder ATR lookback for trailing stop".to_string(),
                    param_type: ParamType::Int { min: 5, max: 50, step: 1 },
                    default_value: json!(14),
                },
                ParamSchema {
                    key: "atr_stop_mult".to_string(),
                    label: "ATR Stop Mult".to_string(),
                    description: "Trailing stop distance in ATR multiples".to_string(),
                    param_type: ParamType::Float { min: 1.0, max: 6.0, step: 0.25 },
                    default_value: json!(2.0),
                },
                ParamSchema {
                    key: "allow_short".to_string(),
                    label: "Allow Short".to_string(),
                    description: "Enable short mean-reversion entries from overbought".to_string(),
                    param_type: ParamType::Bool,
                    default_value: json!(false),
                },
            ],
        }
    }

    fn generate_panel_weights(&self, panel: &VaultPanel, _params: &Value) -> Result<Vec<Vec<f64>>> {
        Ok(vec![vec![0.0; panel.symbols.len()]; panel.dates_sec.len()])
    }

    fn generate_symbol_weights(&self, bars: &[OhlcvBar], params: &Value) -> Result<Vec<f64>> {
        let rsi_p = param_i64(params, "rsi_period", 14, 3, 60) as usize;
        let oversold = param_f64(params, "oversold", 30.0, 5.0, 48.0);
        let overbought = param_f64(params, "overbought", 70.0, 52.0, 95.0).max(oversold + 5.0);
        let atr_p = param_i64(params, "atr_period", 14, 5, 60) as usize;
        let atr_mult = param_f64(params, "atr_stop_mult", 2.0, 0.5, 8.0);
        let allow_short = params
            .get("allow_short")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let n = bars.len();
        let mut weights = vec![0.0f64; n];
        let warmup = rsi_p.max(atr_p) + 2;
        if n <= warmup {
            return Ok(weights);
        }

        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let rsi = compute_wilder_rsi_series(&closes, rsi_p);
        let atr = compute_wilder_atr(bars, atr_p);

        let mut pos = 0.0f64;
        let mut stop_price = 0.0f64;
        for t in warmup..n {
            let (Some(pr), Some(cr), Some(cur_atr)) = (rsi[t - 1], rsi[t], atr[t]) else {
                weights[t] = pos;
                continue;
            };
            let c = closes[t];
            let long_entry = pr <= oversold && cr > oversold;
            let short_entry = pr >= overbought && cr < overbought;

            if pos > 0.0 {
                stop_price = stop_price.max(c - atr_mult * cur_atr);
                if cr >= 50.0 || c < stop_price {
                    pos = 0.0;
                }
            } else if pos < 0.0 {
                stop_price = stop_price.min(c + atr_mult * cur_atr);
                if cr <= 50.0 || c > stop_price {
                    pos = 0.0;
                }
            }

            if pos == 0.0 {
                if long_entry {
                    pos = 1.0;
                    stop_price = c - atr_mult * cur_atr;
                } else if allow_short && short_entry {
                    pos = -1.0;
                    stop_price = c + atr_mult * cur_atr;
                }
            }

            weights[t] = pos;
        }
        Ok(weights)
    }
}

// =========================================================================
// Concrete Strategy #7: build-A-bot `momentum.py` (MACD + Trend EMA)
// =========================================================================

/// Causal Rust port of `build-A-bot` `MomentumStrategy` (MACD signal-line crossover filtered by a higher-order trend EMA and ATR(14) stop).
pub struct MacdEmaMomentumStrategy;

impl Strategy for MacdEmaMomentumStrategy {
    fn meta(&self) -> StrategySpecMeta {
        StrategySpecMeta {
            id: "macd_ema_momentum".to_string(),
            name: "MACD + Trend EMA Momentum (build-A-bot)".to_string(),
            description: "Port of build-A-bot MomentumStrategy: MACD signal-line crossover filtered by higher-order 50-EMA trend regime and Wilder ATR trailing stop.".to_string(),
            scope: StrategyScope::SingleSymbol,
            reference_blueprint: "src/strategies/concrete_strategies/momentum.py".to_string(),
            recommended_vaults: common_single_symbol_vaults(),
            allow_short: true,
            max_gross_leverage: 1.0,
            max_position_weight: 1.0,
            rebalance_cadence_bars: 1,
            feature_lookback_bars: 65,
            max_holding_bars: 25,
            default_friction: FrictionConfig {
                slippage_bps: 3.0,
                commission_bps: 1.0,
                spread_mult: 1.0,
                delay_bars: 0,
            },
            kill_criteria: KillCriteriaConfig::default(),
            param_schema: vec![
                ParamSchema {
                    key: "fast_period".to_string(),
                    label: "MACD Fast EMA".to_string(),
                    description: "Fast EMA period for MACD".to_string(),
                    param_type: ParamType::Int { min: 4, max: 30, step: 1 },
                    default_value: json!(12),
                },
                ParamSchema {
                    key: "slow_period".to_string(),
                    label: "MACD Slow EMA".to_string(),
                    description: "Slow EMA period for MACD".to_string(),
                    param_type: ParamType::Int { min: 10, max: 60, step: 1 },
                    default_value: json!(26),
                },
                ParamSchema {
                    key: "signal_period".to_string(),
                    label: "MACD Signal EMA".to_string(),
                    description: "Signal line smoothing period".to_string(),
                    param_type: ParamType::Int { min: 3, max: 25, step: 1 },
                    default_value: json!(9),
                },
                ParamSchema {
                    key: "trend_ema_period".to_string(),
                    label: "Trend Filter EMA".to_string(),
                    description: "Higher-order EMA trend filter".to_string(),
                    param_type: ParamType::Int { min: 20, max: 200, step: 1 },
                    default_value: json!(50),
                },
                ParamSchema {
                    key: "atr_stop_mult".to_string(),
                    label: "ATR Stop Mult".to_string(),
                    description: "Trailing stop distance in ATR(14) multiples".to_string(),
                    param_type: ParamType::Float { min: 1.0, max: 6.0, step: 0.25 },
                    default_value: json!(2.5),
                },
                ParamSchema {
                    key: "allow_short".to_string(),
                    label: "Allow Short".to_string(),
                    description: "Enable bearish MACD crossover shorts below trend EMA".to_string(),
                    param_type: ParamType::Bool,
                    default_value: json!(false),
                },
            ],
        }
    }

    fn generate_panel_weights(&self, panel: &VaultPanel, _params: &Value) -> Result<Vec<Vec<f64>>> {
        Ok(vec![vec![0.0; panel.symbols.len()]; panel.dates_sec.len()])
    }

    fn generate_symbol_weights(&self, bars: &[OhlcvBar], params: &Value) -> Result<Vec<f64>> {
        let fast_p = param_i64(params, "fast_period", 12, 3, 50) as usize;
        let slow_p = (param_i64(params, "slow_period", 26, 8, 100) as usize).max(fast_p + 2);
        let sig_p = param_i64(params, "signal_period", 9, 2, 40) as usize;
        let trend_p = param_i64(params, "trend_ema_period", 50, 10, 250) as usize;
        let atr_mult = param_f64(params, "atr_stop_mult", 2.5, 0.5, 8.0);
        let allow_short = params
            .get("allow_short")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let n = bars.len();
        let mut weights = vec![0.0f64; n];
        let warmup = (slow_p + sig_p).max(trend_p) + 2;
        if n <= warmup {
            return Ok(weights);
        }

        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let (macd, sig) = compute_macd_series(&closes, fast_p, slow_p, sig_p);
        let trend_ema = compute_ema_series(&closes, trend_p);
        let atr = compute_wilder_atr(bars, 14);

        let mut pos = 0.0f64;
        let mut stop_price = 0.0f64;
        for t in warmup..n {
            let (Some(pm), Some(cm), Some(ps), Some(cs), Some(te), Some(cur_atr)) = (
                macd[t - 1],
                macd[t],
                sig[t - 1],
                sig[t],
                trend_ema[t],
                atr[t],
            ) else {
                weights[t] = pos;
                continue;
            };
            let c = closes[t];
            let bull_cross = pm <= ps && cm > cs;
            let bear_cross = pm >= ps && cm < cs;

            if pos > 0.0 {
                stop_price = stop_price.max(c - atr_mult * cur_atr);
                if bear_cross || c < te || c < stop_price {
                    pos = 0.0;
                }
            } else if pos < 0.0 {
                stop_price = stop_price.min(c + atr_mult * cur_atr);
                if bull_cross || c > te || c > stop_price {
                    pos = 0.0;
                }
            }

            if pos == 0.0 {
                if bull_cross && c > te {
                    pos = 1.0;
                    stop_price = c - atr_mult * cur_atr;
                } else if allow_short && bear_cross && c < te {
                    pos = -1.0;
                    stop_price = c + atr_mult * cur_atr;
                }
            }

            weights[t] = pos;
        }
        Ok(weights)
    }
}

// =========================================================================
// Concrete Strategy #8: build-A-bot `regime_router.py` + `behavior_tagger.py`
// =========================================================================

/// Causal Rust port of `build-A-bot` `RegimeRouterStrategy` + `behavior_tagger` routing trend/range/chop terciles via trailing `NATR(14)` and `|PPO(12, 26)|` ranks.
pub struct NatrPpoRegimeRouterStrategy;

impl Strategy for NatrPpoRegimeRouterStrategy {
    fn meta(&self) -> StrategySpecMeta {
        StrategySpecMeta {
            id: "natr_ppo_regime_router".to_string(),
            name: "NATR/PPO Causal Regime Router (build-A-bot)".to_string(),
            description: "Port of build-A-bot RegimeRouterStrategy + behavior_tagger: causal trailing NATR(14) & |PPO(12,26)| percentile ranks routing trend -> Bollinger breakout, calm range -> RSI mean-reversion, and high-vol chop -> cash stand-down.".to_string(),
            scope: StrategyScope::SingleSymbol,
            reference_blueprint: "src/strategies/concrete_strategies/regime_router.py + behavior_tagger.py".to_string(),
            recommended_vaults: common_single_symbol_vaults(),
            allow_short: true,
            max_gross_leverage: 1.0,
            max_position_weight: 1.0,
            rebalance_cadence_bars: 1,
            feature_lookback_bars: 150,
            max_holding_bars: 25,
            default_friction: FrictionConfig {
                slippage_bps: 3.0,
                commission_bps: 1.0,
                spread_mult: 1.0,
                delay_bars: 0,
            },
            kill_criteria: KillCriteriaConfig::default(),
            param_schema: vec![
                ParamSchema {
                    key: "regime_window".to_string(),
                    label: "Regime Trailing Window".to_string(),
                    description: "Trailing bars for causal NATR & |PPO| percentile rank".to_string(),
                    param_type: ParamType::Int { min: 40, max: 300, step: 5 },
                    default_value: json!(120),
                },
                ParamSchema {
                    key: "min_samples".to_string(),
                    label: "Min Warm Samples".to_string(),
                    description: "Minimum finite bars before exiting cold stand-down".to_string(),
                    param_type: ParamType::Int { min: 20, max: 120, step: 5 },
                    default_value: json!(40),
                },
                ParamSchema {
                    key: "bb_period".to_string(),
                    label: "Trend Breakout BB Period".to_string(),
                    description: "Bollinger period used during trending regimes".to_string(),
                    param_type: ParamType::Int { min: 10, max: 60, step: 1 },
                    default_value: json!(20),
                },
                ParamSchema {
                    key: "rsi_period".to_string(),
                    label: "Range Reversion RSI Period".to_string(),
                    description: "Wilder RSI period used during calm range regimes".to_string(),
                    param_type: ParamType::Int { min: 5, max: 35, step: 1 },
                    default_value: json!(14),
                },
                ParamSchema {
                    key: "atr_stop_mult".to_string(),
                    label: "ATR Stop Mult".to_string(),
                    description: "Trailing stop distance in ATR(14) multiples".to_string(),
                    param_type: ParamType::Float { min: 1.0, max: 6.0, step: 0.25 },
                    default_value: json!(2.5),
                },
                ParamSchema {
                    key: "allow_short".to_string(),
                    label: "Allow Short".to_string(),
                    description: "Allow routed short entries in addition to longs".to_string(),
                    param_type: ParamType::Bool,
                    default_value: json!(false),
                },
            ],
        }
    }

    fn generate_panel_weights(&self, panel: &VaultPanel, _params: &Value) -> Result<Vec<Vec<f64>>> {
        Ok(vec![vec![0.0; panel.symbols.len()]; panel.dates_sec.len()])
    }

    fn generate_symbol_weights(&self, bars: &[OhlcvBar], params: &Value) -> Result<Vec<f64>> {
        let regime_win = param_i64(params, "regime_window", 120, 30, 400) as usize;
        let min_samples =
            (param_i64(params, "min_samples", 40, 15, 200) as usize).min(regime_win);
        let bb_p = param_i64(params, "bb_period", 20, 5, 100) as usize;
        let rsi_p = param_i64(params, "rsi_period", 14, 4, 50) as usize;
        let atr_mult = param_f64(params, "atr_stop_mult", 2.5, 0.5, 8.0);
        let allow_short = params
            .get("allow_short")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let n = bars.len();
        let mut weights = vec![0.0f64; n];
        let warmup = (regime_win + 14).max(bb_p + 2).max(rsi_p + 2).max(30);
        if n <= warmup {
            return Ok(weights);
        }

        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let atr14 = compute_wilder_atr(bars, 14);
        let natr14: Vec<Option<f64>> = (0..n)
            .map(|i| {
                atr14[i].and_then(|a| {
                    if closes[i] > 1e-12 {
                        Some(100.0 * a / closes[i])
                    } else {
                        None
                    }
                })
            })
            .collect();

        let sma12 = compute_sma_series(&closes, 12);
        let sma26 = compute_sma_series(&closes, 26);
        let abs_ppo: Vec<Option<f64>> = (0..n)
            .map(|i| match (sma12[i], sma26[i]) {
                (Some(f), Some(s)) if s.abs() > 1e-12 => Some((100.0 * (f - s) / s).abs()),
                _ => None,
            })
            .collect();

        let (bb_up, bb_mid, bb_lo) = compute_bbands_series(&closes, bb_p, 2.0);
        let rsi = compute_wilder_rsi_series(&closes, rsi_p);

        // Tercile percentile-rank boundaries (`1/3` and `2/3`) partitioning trend strength and volatility regimes.
        const LOW_CUT: f64 = 1.0 / 3.0;
        const HIGH_CUT: f64 = 2.0 / 3.0;

        let mut pos = 0.0f64;
        let mut stop_price = 0.0f64;
        let mut mode: u8 = 0; // 0 = flat, 1 = trend breakout, 2 = range mean-reversion

        for t in warmup..n {
            let start = t + 1 - regime_win;
            let vol_rank = trailing_pctile_rank(&natr14[start..=t], min_samples);
            let trend_rank = trailing_pctile_rank(&abs_ppo[start..=t], min_samples);
            let Some(cur_atr) = atr14[t] else {
                weights[t] = 0.0;
                pos = 0.0;
                mode = 0;
                continue;
            };
            let (Some(vr), Some(tr)) = (vol_rank, trend_rank) else {
                // Cold window -> stand down
                pos = 0.0;
                mode = 0;
                weights[t] = 0.0;
                continue;
            };

            let is_trend = tr >= HIGH_CUT;
            let is_calm_range = tr < LOW_CUT && vr < HIGH_CUT;
            let c = closes[t];

            // Manage active position first
            if pos > 0.0 {
                stop_price = stop_price.max(c - atr_mult * cur_atr);
                let mode_exit = match mode {
                    1 => bb_mid[t].map(|m| c < m).unwrap_or(false),
                    2 => rsi[t].map(|r| r >= 50.0).unwrap_or(false),
                    _ => true,
                };
                if mode_exit || c < stop_price || (!is_trend && !is_calm_range) {
                    pos = 0.0;
                    mode = 0;
                }
            } else if pos < 0.0 {
                stop_price = stop_price.min(c + atr_mult * cur_atr);
                let mode_exit = match mode {
                    1 => bb_mid[t].map(|m| c > m).unwrap_or(false),
                    2 => rsi[t].map(|r| r <= 50.0).unwrap_or(false),
                    _ => true,
                };
                if mode_exit || c > stop_price || (!is_trend && !is_calm_range) {
                    pos = 0.0;
                    mode = 0;
                }
            }

            // Route new entries strictly according to causal regime tag
            if pos == 0.0 {
                if is_trend {
                    if let (Some(pu), Some(cu), Some(pl), Some(cl)) =
                        (bb_up[t - 1], bb_up[t], bb_lo[t - 1], bb_lo[t])
                    {
                        let pc = closes[t - 1];
                        if pc <= pu && c > cu {
                            pos = 1.0;
                            mode = 1;
                            stop_price = c - atr_mult * cur_atr;
                        } else if allow_short && pc >= pl && c < cl {
                            pos = -1.0;
                            mode = 1;
                            stop_price = c + atr_mult * cur_atr;
                        }
                    }
                } else if is_calm_range {
                    if let (Some(pr), Some(cr)) = (rsi[t - 1], rsi[t]) {
                        if pr <= 30.0 && cr > 30.0 {
                            pos = 1.0;
                            mode = 2;
                            stop_price = c - atr_mult * cur_atr;
                        } else if allow_short && pr >= 70.0 && cr < 70.0 {
                            pos = -1.0;
                            mode = 2;
                            stop_price = c + atr_mult * cur_atr;
                        }
                    }
                }
                // High-vol chop / mixed -> stand down (pos stays 0.0)
            }

            weights[t] = pos;
        }
        Ok(weights)
    }
}
