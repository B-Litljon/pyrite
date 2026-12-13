//! Pure-Rust causal ports of `build-A-bot` V3 and Lab microstructure, volatility term structure, and regime features.
//!
//! # Plain-English Role
//! Before Pyrite existed, `build-A-bot` defined four specialized non-TA-Lib quantitative feature
//! families in Python (`src/ml/features/v3_features.py` and `src/lab/features.py`) covering candle
//! wick/coil microstructure, return asymmetry, Parkinson/Kaufman volatility term structure, and
//! Lo-MacKinlay variance ratios. Porting them directly into `pyrite-core` lets researchers plot
//! them interactively, wire them into JSON DSL rules, and export them into IS Parquet bundles with
//! Single Feature Truth—eliminating Python/Rust formula drift.
//!
//! # Exact Mechanism
//! Registers four multi-series `SubPane` indicators under category `"build-A-bot Lab Features"`:
//! 1. `BabV3MicrostructureIndicator` (`bab_v3_microstructure`): Intra-bar `range_coil`, `bar_body_pct`,
//!    `bar_upper_wick_pct`, `bar_lower_wick_pct`, and `vol_rel`.
//! 2. `BabLabMicrostructureIndicator` (`bab_lab_microstructure`): Trailing range percentile `ms_close_pos`,
//!    return z-score `ms_ret_z`, positive-return share `ms_updown_vol`, and lag-1 return autocorrelation `ms_autocorr`.
//! 3. `BabVolTermStructureIndicator` (`bab_vol_term_structure`): Fast/slow `NATR(14)` ratio `vts_natr_ratio`,
//!    Kaufman Efficiency Ratio `vts_kaufman_er`, Parkinson range-to-close vol ratio `vts_parkinson_ratio`,
//!    and `NATR` coefficient of variation `vts_vol_of_vol`.
//! 4. `BabRegimeAutocorrIndicator` (`bab_regime_autocorr`): Fast/slow lag-1 return autocorrelations,
//!    `|return|` volatility-clustering autocorrelation, and the Lo-MacKinlay `k`-horizon variance ratio.

use crate::indicators::atr_bands::compute_wilder_atr;
use crate::indicators::{
    param_i64, Indicator, IndicatorOutput, IndicatorPlacement, IndicatorPoint, IndicatorSeries,
    ParamSchema, ParamType, SeriesStyle,
};
use crate::vault::OhlcvBar;
use anyhow::Result;
use serde_json::{json, Value};

/// Small positive stabilizer (`1e-12`) preventing zero-denominator NaNs in flat-bar feature ratios.
const EPS: f64 = 1e-12;
/// Shared catalog category grouping all four `build-A-bot` custom feature indicators in the UI.
const CATEGORY_BAB_LAB: &str = "build-A-bot Lab Features";

/// Compute causal close-to-close log returns `ln(close_i / close_{i-1})`, returning `None` at index `0` or on non-positive prices.
fn compute_log_returns(bars: &[OhlcvBar]) -> Vec<Option<f64>> {
    let n = bars.len();
    let mut out = vec![None; n];
    for i in 1..n {
        let c1 = bars[i].close;
        let c0 = bars[i - 1].close;
        if c1 > EPS && c0 > EPS && c1.is_finite() && c0.is_finite() {
            out[i] = Some((c1 / c0).ln());
        }
    }
    out
}

/// Compute a strict trailing `window`-bar arithmetic mean over `Option<f64>`, requiring every slot in the window to be `Some`.
fn rolling_mean_opt(vals: &[Option<f64>], window: usize) -> Vec<Option<f64>> {
    let n = vals.len();
    let mut out = vec![None; n];
    if window == 0 || n < window {
        return out;
    }
    for i in (window - 1)..n {
        let slice = &vals[i + 1 - window..=i];
        // Require a complete warm window (`all(is_some)`) so early warm-up gaps never bias rolling averages.
        if slice.iter().all(|v| v.is_some()) {
            let sum: f64 = slice.iter().map(|v| v.unwrap()).sum();
            out[i] = Some(sum / (window as f64));
        }
    }
    out
}

/// Compute a strict trailing `window`-bar Bessel-corrected (`window - 1`) sample variance over `Option<f64>`.
fn rolling_var_opt(vals: &[Option<f64>], window: usize) -> Vec<Option<f64>> {
    let n = vals.len();
    let mut out = vec![None; n];
    if window < 2 || n < window {
        return out;
    }
    for i in (window - 1)..n {
        let slice = &vals[i + 1 - window..=i];
        if slice.iter().all(|v| v.is_some()) {
            let mean: f64 = slice.iter().map(|v| v.unwrap()).sum::<f64>() / (window as f64);
            let sq: f64 = slice
                .iter()
                .map(|v| {
                    let d = v.unwrap() - mean;
                    d * d
                })
                .sum();
            out[i] = Some(sq / ((window - 1) as f64));
        }
    }
    out
}

/// Compute a strict trailing `window`-bar sample standard deviation over `Option<f64>`.
fn rolling_std_opt(vals: &[Option<f64>], window: usize) -> Vec<Option<f64>> {
    rolling_var_opt(vals, window)
        .into_iter()
        .map(|v| v.map(|x| x.max(0.0).sqrt()))
        .collect()
}

/// Compute trailing `window`-pair Pearson lag-1 autocorrelation `corr(x_t, x_{t-1})` clamped to `[-1.0, 1.0]`.
fn rolling_lag1_corr_opt(vals: &[Option<f64>], window: usize) -> Vec<Option<f64>> {
    let n = vals.len();
    let mut out = vec![None; n];
    if window < 3 || n <= window {
        return out;
    }
    // Start at `i = window` so the earliest index `k = i + 1 - window >= 1` always has a valid `k - 1` predecessor.
    for (i, slot) in out.iter_mut().enumerate().take(n).skip(window) {
        let mut xs = Vec::with_capacity(window);
        let mut ys = Vec::with_capacity(window);
        let mut ok = true;
        for k in (i + 1 - window)..=i {
            if let (Some(x), Some(y)) = (vals[k], vals[k - 1]) {
                xs.push(x);
                ys.push(y);
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let mx = xs.iter().sum::<f64>() / (window as f64);
        let my = ys.iter().sum::<f64>() / (window as f64);
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        for j in 0..window {
            let dx = xs[j] - mx;
            let dy = ys[j] - my;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        let denom = (sxx * syy).sqrt();
        if denom > EPS {
            *slot = Some((sxy / denom).clamp(-1.0, 1.0));
        }
    }
    out
}

/// Pack an aligned `Option<f64>` slice into a styled `SeriesStyle::Line` `IndicatorSeries`, filtering non-finite values to `None`.
fn build_line_series(
    bars: &[OhlcvBar],
    id: String,
    label: &str,
    color: &str,
    width: u8,
    dashed: bool,
    vals: &[Option<f64>],
) -> IndicatorSeries {
    let points = bars
        .iter()
        .enumerate()
        .map(|(i, b)| IndicatorPoint {
            time: b.time,
            value: vals[i].filter(|v| v.is_finite()),
            color: None,
        })
        .collect();
    IndicatorSeries {
        id,
        label: label.to_string(),
        style: SeriesStyle::Line {
            color: color.to_string(),
            width,
            dashed,
        },
        points,
    }
}

// =========================================================================
// 1. V3 Base Microstructure (build-A-bot src/ml/features/v3_features.py)
// =========================================================================

/// Causal Rust port of `build-A-bot` `V3BaseFeatures` candle geometry, range coil, and relative volume features.
pub struct BabV3MicrostructureIndicator;

impl Indicator for BabV3MicrostructureIndicator {
    fn id(&self) -> &str {
        "bab_v3_microstructure"
    }

    fn name(&self) -> &str {
        "V3 Bar Microstructure & Coil (build-A-bot)"
    }

    fn category(&self) -> &str {
        CATEGORY_BAB_LAB
    }

    fn description(&self) -> &str {
        "Port of build-A-bot V3BaseFeatures microstructure: range_coil, bar_body_pct, upper/lower wick toxicity, and relative volume."
    }

    fn placement(&self) -> IndicatorPlacement {
        IndicatorPlacement::SubPane
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        vec![
            ParamSchema {
                key: "coil_window".to_string(),
                label: "Coil Window".to_string(),
                description: "Rolling bar-range window for range_coil compression".to_string(),
                param_type: ParamType::Int {
                    min: 3,
                    max: 60,
                    step: 1,
                },
                default_value: json!(10),
            },
            ParamSchema {
                key: "vol_window".to_string(),
                label: "Volume Window".to_string(),
                description: "Rolling volume baseline window for vol_rel".to_string(),
                param_type: ParamType::Int {
                    min: 5,
                    max: 100,
                    step: 1,
                },
                default_value: json!(20),
            },
        ]
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let coil_w = param_i64(params, "coil_window", 10, 2, 100) as usize;
        let vol_w = param_i64(params, "vol_window", 20, 2, 200) as usize;

        let n = bars.len();
        let ranges: Vec<Option<f64>> = bars.iter().map(|b| Some((b.high - b.low).max(0.0))).collect();
        let vols: Vec<Option<f64>> = bars.iter().map(|b| Some(b.volume.max(0.0))).collect();
        let mean_range = rolling_mean_opt(&ranges, coil_w);
        let mean_vol = rolling_mean_opt(&vols, vol_w);

        let mut range_coil = vec![None; n];
        let mut body_pct = vec![None; n];
        let mut upper_wick = vec![None; n];
        let mut lower_wick = vec![None; n];
        let mut vol_rel = vec![None; n];

        for i in 0..n {
            let b = &bars[i];
            let hl = (b.high - b.low).max(0.0);
            let denom = hl + 1e-6;
            let avg_r = mean_range[i].unwrap_or(1.0);
            range_coil[i] = Some(hl / (avg_r + 1e-6));
            body_pct[i] = Some((b.close - b.open).abs() / denom);
            upper_wick[i] = Some((b.high - b.open.max(b.close)).max(0.0) / denom);
            lower_wick[i] = Some((b.open.min(b.close) - b.low).max(0.0) / denom);
            vol_rel[i] = match mean_vol[i] {
                Some(mv) if mv > EPS && b.volume.is_finite() => Some(b.volume / mv),
                _ => Some(1.0),
            };
        }

        Ok(IndicatorOutput {
            indicator_id: self.id().to_string(),
            instance_id: instance_id.to_string(),
            title: format!("V3 Microstructure (coil={}, vol={})", coil_w, vol_w),
            placement: self.placement(),
            reference_lines: vec![0.5, 1.0],
            series: vec![
                build_line_series(
                    bars,
                    format!("{}_range_coil", instance_id),
                    "range_coil",
                    "#38bdf8",
                    2,
                    false,
                    &range_coil,
                ),
                build_line_series(
                    bars,
                    format!("{}_body_pct", instance_id),
                    "bar_body_pct",
                    "#22c55e",
                    1,
                    false,
                    &body_pct,
                ),
                build_line_series(
                    bars,
                    format!("{}_upper_wick", instance_id),
                    "bar_upper_wick_pct",
                    "#f43f5e",
                    1,
                    true,
                    &upper_wick,
                ),
                build_line_series(
                    bars,
                    format!("{}_lower_wick", instance_id),
                    "bar_lower_wick_pct",
                    "#f59e0b",
                    1,
                    true,
                    &lower_wick,
                ),
                build_line_series(
                    bars,
                    format!("{}_vol_rel", instance_id),
                    "vol_rel",
                    "#a78bfa",
                    1,
                    false,
                    &vol_rel,
                ),
            ],
        })
    }
}

// =========================================================================
// 2. Lab Microstructure Features (build-A-bot src/lab/features.py)
// =========================================================================

/// Causal Rust port of `build-A-bot` `LabMicrostructureFeatures` (`ms_close_pos`, `ms_ret_z`, `ms_updown_vol`, `ms_autocorr`).
pub struct BabLabMicrostructureIndicator;

impl Indicator for BabLabMicrostructureIndicator {
    fn id(&self) -> &str {
        "bab_lab_microstructure"
    }

    fn name(&self) -> &str {
        "Lab Microstructure Suite (build-A-bot)"
    }

    fn category(&self) -> &str {
        CATEGORY_BAB_LAB
    }

    fn description(&self) -> &str {
        "Port of build-A-bot LabMicrostructureFeatures: ms_close_pos, ms_ret_z, ms_updown_vol, and lag-1 return autocorrelation."
    }

    fn placement(&self) -> IndicatorPlacement {
        IndicatorPlacement::SubPane
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        vec![
            ParamSchema {
                key: "range_window".to_string(),
                label: "Range / Autocorr Window".to_string(),
                description: "Trailing window for close position and return autocorrelation".to_string(),
                param_type: ParamType::Int {
                    min: 5,
                    max: 100,
                    step: 1,
                },
                default_value: json!(20),
            },
            ParamSchema {
                key: "ret_window".to_string(),
                label: "Return Window".to_string(),
                description: "Trailing window for return z-score and up/down asymmetry".to_string(),
                param_type: ParamType::Int {
                    min: 4,
                    max: 60,
                    step: 1,
                },
                default_value: json!(10),
            },
        ]
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let range_w = param_i64(params, "range_window", 20, 4, 200) as usize;
        let ret_w = param_i64(params, "ret_window", 10, 3, 120) as usize;
        let n = bars.len();

        let rets = compute_log_returns(bars);
        let ret_mean = rolling_mean_opt(&rets, ret_w);
        let ret_std = rolling_std_opt(&rets, ret_w);

        let pos_rets: Vec<Option<f64>> = rets.iter().map(|r| r.map(|v| v.max(0.0))).collect();
        let abs_rets: Vec<Option<f64>> = rets.iter().map(|r| r.map(|v| v.abs())).collect();
        let mean_pos = rolling_mean_opt(&pos_rets, ret_w);
        let mean_abs = rolling_mean_opt(&abs_rets, ret_w);
        let autocorr = rolling_lag1_corr_opt(&rets, range_w);

        let mut close_pos = vec![None; n];
        let mut ret_z = vec![None; n];
        let mut updown_vol = vec![None; n];

        for i in 0..n {
            if i + 1 >= range_w {
                let mut hi = f64::NEG_INFINITY;
                let mut lo = f64::INFINITY;
                for b in &bars[i + 1 - range_w..=i] {
                    hi = hi.max(b.high);
                    lo = lo.min(b.low);
                }
                close_pos[i] = Some((bars[i].close - lo) / (hi - lo + EPS));
            }
            if let (Some(r), Some(m), Some(s)) = (rets[i], ret_mean[i], ret_std[i]) {
                ret_z[i] = Some((r - m) / (s + EPS));
            }
            if let (Some(mp), Some(ma)) = (mean_pos[i], mean_abs[i]) {
                updown_vol[i] = Some(mp / (ma + EPS));
            }
        }

        Ok(IndicatorOutput {
            indicator_id: self.id().to_string(),
            instance_id: instance_id.to_string(),
            title: format!("Lab Microstructure ({}/{})", range_w, ret_w),
            placement: self.placement(),
            reference_lines: vec![0.0, 0.5, 1.0],
            series: vec![
                build_line_series(
                    bars,
                    format!("{}_ms_close_pos", instance_id),
                    "ms_close_pos",
                    "#38bdf8",
                    2,
                    false,
                    &close_pos,
                ),
                build_line_series(
                    bars,
                    format!("{}_ms_ret_z", instance_id),
                    "ms_ret_z",
                    "#f59e0b",
                    1,
                    false,
                    &ret_z,
                ),
                build_line_series(
                    bars,
                    format!("{}_ms_updown_vol", instance_id),
                    "ms_updown_vol",
                    "#22c55e",
                    1,
                    false,
                    &updown_vol,
                ),
                build_line_series(
                    bars,
                    format!("{}_ms_autocorr", instance_id),
                    "ms_autocorr",
                    "#a78bfa",
                    1,
                    true,
                    &autocorr,
                ),
            ],
        })
    }
}

// =========================================================================
// 3. Lab Volatility Term Structure (build-A-bot src/lab/features.py)
// =========================================================================

/// Causal Rust port of `build-A-bot` `LabVolatilityTermStructureFeatures` (NATR ratio, Kaufman ER, Parkinson/CC ratio, vol-of-vol).
pub struct BabVolTermStructureIndicator;

impl Indicator for BabVolTermStructureIndicator {
    fn id(&self) -> &str {
        "bab_vol_term_structure"
    }

    fn name(&self) -> &str {
        "Lab Volatility Term Structure (build-A-bot)"
    }

    fn category(&self) -> &str {
        CATEGORY_BAB_LAB
    }

    fn description(&self) -> &str {
        "Port of build-A-bot LabVolatilityTermStructureFeatures: NATR 5/20 ratio, Kaufman Efficiency Ratio, Parkinson/CC ratio, and vol-of-vol."
    }

    fn placement(&self) -> IndicatorPlacement {
        IndicatorPlacement::SubPane
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        vec![
            ParamSchema {
                key: "short_window".to_string(),
                label: "Short NATR Window".to_string(),
                description: "Fast NATR smoothing window".to_string(),
                param_type: ParamType::Int {
                    min: 2,
                    max: 30,
                    step: 1,
                },
                default_value: json!(5),
            },
            ParamSchema {
                key: "long_window".to_string(),
                label: "Long NATR / VoV Window".to_string(),
                description: "Baseline NATR and vol-of-vol window".to_string(),
                param_type: ParamType::Int {
                    min: 10,
                    max: 120,
                    step: 1,
                },
                default_value: json!(20),
            },
            ParamSchema {
                key: "er_window".to_string(),
                label: "Kaufman ER / Parkinson Window".to_string(),
                description: "Path efficiency and Parkinson range-vol window".to_string(),
                param_type: ParamType::Int {
                    min: 4,
                    max: 60,
                    step: 1,
                },
                default_value: json!(10),
            },
        ]
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let short_w = param_i64(params, "short_window", 5, 2, 60) as usize;
        let long_w = (param_i64(params, "long_window", 20, 5, 200) as usize).max(short_w + 1);
        let er_w = param_i64(params, "er_window", 10, 3, 100) as usize;
        let n = bars.len();

        let atr14 = compute_wilder_atr(bars, 14);
        let natr14: Vec<Option<f64>> = (0..n)
            .map(|i| {
                atr14[i].and_then(|a| {
                    let c = bars[i].close;
                    if c > EPS {
                        Some(100.0 * a / c)
                    } else {
                        None
                    }
                })
            })
            .collect();

        let natr_short = rolling_mean_opt(&natr14, short_w);
        let natr_long = rolling_mean_opt(&natr14, long_w);
        let natr_std = rolling_std_opt(&natr14, long_w);

        let rets = compute_log_returns(bars);
        let ret_std = rolling_std_opt(&rets, er_w);

        let hl_log_sq: Vec<Option<f64>> = bars
            .iter()
            .map(|b| {
                if b.high > EPS && b.low > EPS {
                    let lr = (b.high / (b.low + EPS)).ln();
                    Some(lr * lr)
                } else {
                    None
                }
            })
            .collect();
        let hl_mean = rolling_mean_opt(&hl_log_sq, er_w);
        // Parkinson (1980) high-low range variance scaling constant `4 * ln(2)`.
        let parkinson_denom = 4.0 * 2.0_f64.ln();

        let mut vts_natr_ratio = vec![None; n];
        let mut vts_kaufman_er = vec![None; n];
        let mut vts_parkinson_ratio = vec![None; n];
        let mut vts_vol_of_vol = vec![None; n];

        for i in 0..n {
            if let (Some(ns), Some(nl)) = (natr_short[i], natr_long[i]) {
                vts_natr_ratio[i] = Some(ns / (nl + EPS));
            }
            // Kaufman Efficiency Ratio: net directional displacement divided by total bar-by-bar path length (`0..=1`).
            if i >= er_w {
                let net_disp = (bars[i].close - bars[i - er_w].close).abs();
                let mut path_sum = 0.0;
                for k in (i + 1 - er_w)..=i {
                    path_sum += (bars[k].close - bars[k - 1].close).abs();
                }
                vts_kaufman_er[i] = Some(net_disp / (path_sum + EPS));
            }
            if let (Some(hm), Some(rs)) = (hl_mean[i], ret_std[i]) {
                let park = (hm.max(0.0) / parkinson_denom).sqrt();
                vts_parkinson_ratio[i] = Some(park / (rs + EPS));
            }
            if let (Some(nsd), Some(nl)) = (natr_std[i], natr_long[i]) {
                vts_vol_of_vol[i] = Some(nsd / (nl + EPS));
            }
        }

        Ok(IndicatorOutput {
            indicator_id: self.id().to_string(),
            instance_id: instance_id.to_string(),
            title: format!("Vol Term Structure ({}/{}, ER={})", short_w, long_w, er_w),
            placement: self.placement(),
            reference_lines: vec![0.5, 1.0],
            series: vec![
                build_line_series(
                    bars,
                    format!("{}_natr_ratio", instance_id),
                    "vts_natr_ratio",
                    "#38bdf8",
                    2,
                    false,
                    &vts_natr_ratio,
                ),
                build_line_series(
                    bars,
                    format!("{}_kaufman_er", instance_id),
                    "vts_kaufman_er",
                    "#22c55e",
                    2,
                    false,
                    &vts_kaufman_er,
                ),
                build_line_series(
                    bars,
                    format!("{}_parkinson_ratio", instance_id),
                    "vts_parkinson_ratio",
                    "#f59e0b",
                    1,
                    false,
                    &vts_parkinson_ratio,
                ),
                build_line_series(
                    bars,
                    format!("{}_vol_of_vol", instance_id),
                    "vts_vol_of_vol",
                    "#f43f5e",
                    1,
                    true,
                    &vts_vol_of_vol,
                ),
            ],
        })
    }
}

// =========================================================================
// 4. Lab Regime Autocorrelation & Variance Ratio (build-A-bot src/lab/features.py)
// =========================================================================

/// Causal Rust port of `build-A-bot` `LabRegimeAutocorrFeatures` (fast/slow return autocorr, `|return|` clustering, Lo-MacKinlay VR).
pub struct BabRegimeAutocorrIndicator;

impl Indicator for BabRegimeAutocorrIndicator {
    fn id(&self) -> &str {
        "bab_regime_autocorr"
    }

    fn name(&self) -> &str {
        "Lab Regime Autocorr & Variance Ratio (build-A-bot)"
    }

    fn category(&self) -> &str {
        CATEGORY_BAB_LAB
    }

    fn description(&self) -> &str {
        "Port of build-A-bot LabRegimeAutocorrFeatures: fast/slow lag-1 return autocorrelation, |return| volatility clustering, and Lo-MacKinlay variance ratio."
    }

    fn placement(&self) -> IndicatorPlacement {
        IndicatorPlacement::SubPane
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        vec![
            ParamSchema {
                key: "fast_window".to_string(),
                label: "Fast Autocorr / VR Horizon".to_string(),
                description: "Short autocorrelation and variance-ratio horizon".to_string(),
                param_type: ParamType::Int {
                    min: 4,
                    max: 40,
                    step: 1,
                },
                default_value: json!(10),
            },
            ParamSchema {
                key: "slow_window".to_string(),
                label: "Slow Autocorr Window".to_string(),
                description: "Slow return autocorrelation window".to_string(),
                param_type: ParamType::Int {
                    min: 15,
                    max: 150,
                    step: 1,
                },
                default_value: json!(50),
            },
            ParamSchema {
                key: "vol_window".to_string(),
                label: "Vol Clustering / VR Window".to_string(),
                description: "Window for |return| autocorrelation and variance ratio".to_string(),
                param_type: ParamType::Int {
                    min: 10,
                    max: 100,
                    step: 1,
                },
                default_value: json!(20),
            },
        ]
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let fast_w = param_i64(params, "fast_window", 10, 3, 60) as usize;
        let slow_w = (param_i64(params, "slow_window", 50, 10, 200) as usize).max(fast_w + 5);
        let vol_w = param_i64(params, "vol_window", 20, 5, 150) as usize;
        let n = bars.len();

        let rets = compute_log_returns(bars);
        let abs_rets: Vec<Option<f64>> = rets.iter().map(|r| r.map(|v| v.abs())).collect();

        let ac_fast = rolling_lag1_corr_opt(&rets, fast_w);
        let ac_slow = rolling_lag1_corr_opt(&rets, slow_w);
        let ac_abs = rolling_lag1_corr_opt(&abs_rets, vol_w);

        // Lo-MacKinlay Variance Ratio `VR(k) = Var(r_{t, t-k}) / (k * Var(r_1))`:
        // `VR(k) == 1.0` under a random walk, `> 1.0` under positive serial momentum, and `< 1.0` under mean reversion.
        let mut ret_k = vec![None; n];
        for i in fast_w..n {
            let c1 = bars[i].close;
            let c0 = bars[i - fast_w].close;
            if c1 > EPS && c0 > EPS {
                ret_k[i] = Some(c1.ln() - c0.ln());
            }
        }
        let var_1 = rolling_var_opt(&rets, vol_w);
        let var_k = rolling_var_opt(&ret_k, vol_w);
        let mut vr = vec![None; n];
        for i in 0..n {
            if let (Some(vk), Some(v1)) = (var_k[i], var_1[i]) {
                vr[i] = Some(vk / ((fast_w as f64) * v1 + EPS));
            }
        }

        Ok(IndicatorOutput {
            indicator_id: self.id().to_string(),
            instance_id: instance_id.to_string(),
            title: format!("Regime Autocorr ({}/{}, VR={})", fast_w, slow_w, vol_w),
            placement: self.placement(),
            reference_lines: vec![0.0, 1.0],
            series: vec![
                build_line_series(
                    bars,
                    format!("{}_ac_fast", instance_id),
                    "rac_ret_autocorr_fast",
                    "#38bdf8",
                    2,
                    false,
                    &ac_fast,
                ),
                build_line_series(
                    bars,
                    format!("{}_ac_slow", instance_id),
                    "rac_ret_autocorr_slow",
                    "#a78bfa",
                    2,
                    false,
                    &ac_slow,
                ),
                build_line_series(
                    bars,
                    format!("{}_ac_abs", instance_id),
                    "rac_abs_autocorr",
                    "#f59e0b",
                    1,
                    true,
                    &ac_abs,
                ),
                build_line_series(
                    bars,
                    format!("{}_vr", instance_id),
                    "rac_variance_ratio",
                    "#22c55e",
                    1,
                    false,
                    &vr,
                ),
            ],
        })
    }
}
