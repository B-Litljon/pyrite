//! Causal short-vs-long annualized realized volatility (%) and stress-regime spread indicator.
//!
//! # Plain-English Role
//! Strategies that behave well in calm markets often blow up during volatility expansions (and vice
//! versa). `vol_regime` compares trailing short-horizon realized volatility against a long-horizon
//! baseline so researchers and DSL gating rules can detect calm (`RV_short < RV_long`), elevated
//! (`1.0 <= ratio < stress_ratio`), and high-stress (`ratio >= stress_ratio`) market states causally.
//!
//! # Exact Mechanism
//! 1. Computes close-to-close log returns `ln(close_i / close_{i-1})` (with index `0` marked `NaN`).
//! 2. At each bar `i`, computes Bessel-corrected (`cnt - 1`) sample standard deviations over trailing
//!    windows `short_window` and `long_window`, annualizing both to percentages via `sqrt(ann_factor) * 100.0`.
//! 3. Emits three `SubPane` traces: `RV Spread (S-L)` (a 3-color histogram colored emerald below `1.0x`,
//!    amber between `1.0x` and `stress_ratio`, and red at or above `stress_ratio`), `RV <short> (%)`,
//!    and `RV <long> (%)`.

use super::{
    param_f64, param_i64, Indicator, IndicatorOutput, IndicatorPlacement, IndicatorPoint,
    IndicatorSeries, ParamSchema, ParamType, SeriesStyle,
};
use crate::vault::OhlcvBar;
use anyhow::Result;
use serde_json::{json, Value};

/// Sub-pane volatility regime indicator tracking short/long annualized realized volatility and their spread.
pub struct VolRegimeIndicator;

impl Indicator for VolRegimeIndicator {
    fn id(&self) -> &str {
        "vol_regime"
    }

    fn name(&self) -> &str {
        "Realized Volatility Regime"
    }

    fn description(&self) -> &str {
        "Causal short/long annualized realized volatility (%) and stress-regime ratio."
    }

    fn placement(&self) -> IndicatorPlacement {
        IndicatorPlacement::SubPane
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        vec![
            ParamSchema {
                key: "short_window".to_string(),
                label: "Short Window".to_string(),
                description: "Short realized-vol rolling window".to_string(),
                param_type: ParamType::Int {
                    min: 5,
                    max: 60,
                    step: 1,
                },
                default_value: json!(21),
            },
            ParamSchema {
                key: "long_window".to_string(),
                label: "Long Window".to_string(),
                description: "Long baseline volatility window".to_string(),
                param_type: ParamType::Int {
                    min: 20,
                    max: 252,
                    step: 1,
                },
                default_value: json!(126),
            },
            ParamSchema {
                key: "ann_factor".to_string(),
                label: "Periods/Year".to_string(),
                description: "Annualization factor (252 equities/FX, 365 crypto)".to_string(),
                param_type: ParamType::Float {
                    min: 12.0,
                    max: 365.0,
                    step: 1.0,
                },
                default_value: json!(252.0),
            },
            ParamSchema {
                key: "stress_ratio".to_string(),
                label: "Stress Threshold".to_string(),
                description: "Short/Long RV ratio above which regime turns high-vol stress"
                    .to_string(),
                param_type: ParamType::Float {
                    min: 1.0,
                    max: 2.5,
                    step: 0.05,
                },
                default_value: json!(1.25),
            },
        ]
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let short_w = param_i64(params, "short_window", 21, 5, 60) as usize;
        let long_w = param_i64(params, "long_window", 126, 20, 252) as usize;
        let ann = param_f64(params, "ann_factor", 252.0, 12.0, 365.0);
        let stress_ratio = param_f64(params, "stress_ratio", 1.25, 1.0, 2.5);
        let ann_sqrt = ann.sqrt();

        let n = bars.len();
        let mut log_rets = vec![f64::NAN; n];
        for i in 1..n {
            if bars[i].close > 0.0 && bars[i - 1].close > 0.0 {
                log_rets[i] = (bars[i].close / bars[i - 1].close).ln();
            }
        }

        let mut short_pts = Vec::with_capacity(n);
        let mut long_pts = Vec::with_capacity(n);
        let mut regime_pts = Vec::with_capacity(n);

        for (i, bar) in bars.iter().enumerate().take(n) {
            let t = bar.time;
            // Annualize per-bar standard deviation into percentage points (`sigma_bar * sqrt(ann) * 100`).
            let rv_s = rolling_std(&log_rets, i, short_w).map(|sd| sd * ann_sqrt * 100.0);
            let rv_l = rolling_std(&log_rets, i, long_w).map(|sd| sd * ann_sqrt * 100.0);

            short_pts.push(IndicatorPoint {
                time: t,
                value: rv_s,
                color: None,
            });
            long_pts.push(IndicatorPoint {
                time: t,
                value: rv_l,
                color: None,
            });

            // Color-code the `(RV_short - RV_long)` spread bar by the multiplicative `RV_short / RV_long` stress ratio.
            let (reg_val, reg_col) = match (rv_s, rv_l) {
                (Some(s), Some(l)) if l > 1e-6 => {
                    let ratio = s / l;
                    let col = if ratio >= stress_ratio {
                        "#ef4444"
                    } else if ratio >= 1.0 {
                        "#f59e0b"
                    } else {
                        "#10b981"
                    };
                    (Some(s - l), Some(col.to_string()))
                }
                _ => (None, None),
            };
            regime_pts.push(IndicatorPoint {
                time: t,
                value: reg_val,
                color: reg_col,
            });
        }

        Ok(IndicatorOutput {
            indicator_id: self.id().to_string(),
            instance_id: instance_id.to_string(),
            title: format!("Vol Regime ({short_w}/{long_w}) %"),
            placement: self.placement(),
            reference_lines: vec![0.0],
            series: vec![
                IndicatorSeries {
                    id: format!("{instance_id}_regime_spread"),
                    label: "RV Spread (S-L)".to_string(),
                    style: SeriesStyle::Histogram {
                        up_color: "#ef4444".to_string(),
                        down_color: "#10b981".to_string(),
                    },
                    points: regime_pts,
                },
                IndicatorSeries {
                    id: format!("{instance_id}_rv_short"),
                    label: format!("RV {short_w} (%)"),
                    style: SeriesStyle::Line {
                        color: "#38bdf8".to_string(),
                        width: 2,
                        dashed: false,
                    },
                    points: short_pts,
                },
                IndicatorSeries {
                    id: format!("{instance_id}_rv_long"),
                    label: format!("RV {long_w} (%)"),
                    style: SeriesStyle::Line {
                        color: "#94a3b8".to_string(),
                        width: 1,
                        dashed: true,
                    },
                    points: long_pts,
                },
            ],
        })
    }
}

/// Compute Bessel-corrected (`cnt - 1`) sample standard deviation over finite values in `vals[end_idx + 1 - win ..= end_idx]`.
fn rolling_std(vals: &[f64], end_idx: usize, win: usize) -> Option<f64> {
    if end_idx + 1 < win {
        return None;
    }
    let start = end_idx + 1 - win;
    let slice = &vals[start..=end_idx];
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for &x in slice {
        if x.is_finite() {
            sum += x;
            cnt += 1;
        }
    }
    if cnt < 2 {
        return None;
    }
    let mean = sum / (cnt as f64);
    let mut sq = 0.0;
    for &x in slice {
        if x.is_finite() {
            let d = x - mean;
            sq += d * d;
        }
    }
    Some((sq / ((cnt - 1) as f64)).sqrt())
}
