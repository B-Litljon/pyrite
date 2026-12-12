use crate::indicators::atr_bands::compute_wilder_atr;
use crate::indicators::{param_f64, param_i64, ParamSchema, ParamType};
use crate::vault::{OhlcvBar, VaultPanel};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrategyScope {
    MultiAssetVault,
    SingleSymbol,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrictionConfig {
    pub slippage_bps: f64,
    pub commission_bps: f64,
    pub spread_mult: f64,
    pub delay_bars: usize,
}

impl FrictionConfig {
    pub fn effective_cost_bps(&self) -> f64 {
        self.slippage_bps * self.spread_mult + self.commission_bps
    }

    pub fn stressed_2x(&self, extra_delay: usize) -> Self {
        Self {
            slippage_bps: self.slippage_bps * 2.0,
            commission_bps: self.commission_bps * 2.0,
            spread_mult: self.spread_mult,
            delay_bars: self.delay_bars + extra_delay,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KillCriteriaConfig {
    pub min_dsr: f64,
    pub max_pbo: f64,
    pub min_sharpe_after_2x_friction: f64,
    pub max_drawdown: f64,
    pub min_oos_trades: usize,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategySpecMeta {
    pub id: String,
    pub name: String,
    pub description: String,
    pub scope: StrategyScope,
    pub reference_blueprint: String,
    pub recommended_vaults: Vec<String>,
    pub allow_short: bool,
    pub max_gross_leverage: f64,
    pub max_position_weight: f64,
    pub rebalance_cadence_bars: usize,
    pub feature_lookback_bars: usize,
    pub max_holding_bars: usize,
    pub default_friction: FrictionConfig,
    pub kill_criteria: KillCriteriaConfig,
    pub param_schema: Vec<ParamSchema>,
}

pub trait Strategy: Send + Sync {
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
    pub fn with_defaults() -> Self {
        let mut reg = Self {
            order: Vec::new(),
            map: HashMap::new(),
        };
        reg.register(Arc::new(EtfVolManagedCorrRiskParity));
        reg.register(Arc::new(CryptoVolManagedTsmom));
        reg.register(Arc::new(DonchianAtrBreakout));
        reg
    }

    pub fn register(&mut self, strat: Arc<dyn Strategy>) {
        let id = strat.meta().id;
        if !self.map.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.map.insert(id, strat);
    }

    pub fn catalog(&self) -> Vec<StrategySpecMeta> {
        self.order
            .iter()
            .filter_map(|id| self.map.get(id).map(|s| s.meta()))
            .collect()
    }

    pub fn get(&self, id: &str) -> Option<Arc<dyn Strategy>> {
        self.map.get(id).cloned()
    }
}

// =========================================================================
// Reference Native Rust Strategy #1:
// Exact port of build-A-bot `candidates/etf20_cand_03_vol_managed_corr_risk_parity.py`
// =========================================================================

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
                    let mut sum_pos = 0.0;
                    for k in 0..n_active {
                        if k != i {
                            sum_pos += corr[i][k].max(0.0);
                        }
                    }
                    sum_pos / ((n_active - 1) as f64)
                } else {
                    0.0
                };

                v_med_eff[i] = v_m_act[i].max(0.002);
                u[i] = trend_gate / (v_med_eff[i] * (1.0 + corr_penalty * avg_pos_corr));
            }

            // Sector risk equalization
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
                for tau in (t + 1 - vix_win)..=t {
                    if panel.vix[tau].is_finite() {
                        valid.push(panel.vix[tau]);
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

fn compute_pairwise_corr(
    ret_mat: &[Vec<f64>],
    start: usize,
    end: usize,
    active_cols: &[usize],
) -> Vec<Vec<f64>> {
    let n_cols = active_cols.len();
    let n_rows = end - start;
    let mut corr = vec![vec![0.0f64; n_cols]; n_cols];
    for i in 0..n_cols {
        corr[i][i] = 1.0;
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
            if (t - warmup) % cadence != 0 {
                weights[t] = prev_w.clone();
                continue;
            }

            let m = spot_idxs.len();
            let mut vols = vec![0.85f64; m];
            let mut raw = vec![0.0f64; m];

            for (lk, &si) in spot_idxs.iter().enumerate() {
                let mut sum = 0.0;
                for tau in (t + 1 - vol_win)..=t {
                    sum += log_ret[tau][si];
                }
                let mean = sum / (vol_win as f64);
                let mut sq = 0.0;
                for tau in (t + 1 - vol_win)..=t {
                    let d = log_ret[tau][si] - mean;
                    sq += d * d;
                }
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
