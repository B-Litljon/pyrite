//! Causal Keltner-style ATR volatility bands (`EMA +/- multiplier * Wilder ATR`) and shared ATR primitive.
//!
//! # Plain-English Role
//! `atr_bands` overlays a smooth exponential moving average centerline surrounded by volatility-adaptive
//! upper and lower channels scaled to Wilder's Average True Range (ATR). It helps visualize breakout
//! thresholds and trailing-stop distances on the price chart, while exporting `compute_wilder_atr` as
//! the shared stop-sizing primitive across Pyrite's DSL and native strategies.
//!
//! # Exact Mechanism
//! 1. Computes `basis = EMA(close, ema_period)` via `compute_ema_series` and `atr = WilderATR(bars, atr_period)`.
//! 2. Emits three `PriceOverlay` traces (`Upper ATR`, `EMA <ema_period>`, `Lower ATR`); envelope values
//!    remain `None` until *both* `ema_period` and `atr_period` lookbacks have warmed up.
//! 3. `compute_wilder_atr` defines True Range at bar `0` as `high - low` and at bar `i >= 1` as
//!    `max(high - low, |high - prev_close|, |low - prev_close|)`, seeds bar `period - 1` with the simple
//!    average of `tr[0..period]`, and updates subsequent bars via Wilder's RMA recurrence
//!    `atr_i = (atr_{i-1} * (period - 1) + tr_i) / period`.

use super::{
    compute_ema_series, param_f64, param_i64, Indicator, IndicatorOutput, IndicatorPlacement,
    IndicatorPoint, IndicatorSeries, ParamSchema, ParamType, SeriesStyle,
};
use crate::vault::OhlcvBar;
use anyhow::Result;
use serde_json::{json, Value};

/// Price-overlay indicator plotting an EMA centerline with `+/- multiplier * Wilder ATR` envelopes.
pub struct AtrBandsIndicator;

impl Indicator for AtrBandsIndicator {
    fn id(&self) -> &str {
        "atr_bands"
    }

    fn name(&self) -> &str {
        "ATR Bands"
    }

    fn description(&self) -> &str {
        "Causal EMA centerline with Wilder ATR upper and lower volatility envelopes."
    }

    fn placement(&self) -> IndicatorPlacement {
        IndicatorPlacement::PriceOverlay
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        vec![
            ParamSchema {
                key: "ema_period".to_string(),
                label: "Basis EMA".to_string(),
                description: "Centerline EMA lookback".to_string(),
                param_type: ParamType::Int {
                    min: 2,
                    max: 200,
                    step: 1,
                },
                default_value: json!(20),
            },
            ParamSchema {
                key: "atr_period".to_string(),
                label: "ATR Period".to_string(),
                description: "Wilder ATR smoothing lookback".to_string(),
                param_type: ParamType::Int {
                    min: 2,
                    max: 100,
                    step: 1,
                },
                default_value: json!(14),
            },
            ParamSchema {
                key: "multiplier".to_string(),
                label: "ATR Multiplier".to_string(),
                description: "Channel width in multiples of ATR".to_string(),
                param_type: ParamType::Float {
                    min: 0.5,
                    max: 6.0,
                    step: 0.1,
                },
                default_value: json!(2.0),
            },
        ]
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let ema_p = param_i64(params, "ema_period", 20, 2, 200) as usize;
        let atr_p = param_i64(params, "atr_period", 14, 2, 100) as usize;
        let mult = param_f64(params, "multiplier", 2.0, 0.5, 6.0);

        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let basis = compute_ema_series(&closes, ema_p);
        let atr = compute_wilder_atr(bars, atr_p);

        let mut basis_pts = Vec::with_capacity(bars.len());
        let mut upper_pts = Vec::with_capacity(bars.len());
        let mut lower_pts = Vec::with_capacity(bars.len());

        // Emit `basis` as soon as `ema_p` warms up, and emit upper/lower bands once both `ema_p` and `atr_p` are ready.
        for i in 0..bars.len() {
            let t = bars[i].time;
            let (b_val, u_val, l_val) = match (basis[i], atr[i]) {
                (Some(b), Some(a)) => (Some(b), Some(b + mult * a), Some(b - mult * a)),
                (Some(b), None) => (Some(b), None, None),
                _ => (None, None, None),
            };
            basis_pts.push(IndicatorPoint {
                time: t,
                value: b_val,
                color: None,
            });
            upper_pts.push(IndicatorPoint {
                time: t,
                value: u_val,
                color: None,
            });
            lower_pts.push(IndicatorPoint {
                time: t,
                value: l_val,
                color: None,
            });
        }

        Ok(IndicatorOutput {
            indicator_id: self.id().to_string(),
            instance_id: instance_id.to_string(),
            title: format!("ATR Bands ({ema_p}, {atr_p}, {mult:.1}x)"),
            placement: self.placement(),
            reference_lines: Vec::new(),
            series: vec![
                IndicatorSeries {
                    id: format!("{instance_id}_upper"),
                    label: "Upper ATR".to_string(),
                    style: SeriesStyle::Line {
                        color: "#f59e0b".to_string(),
                        width: 1,
                        dashed: true,
                    },
                    points: upper_pts,
                },
                IndicatorSeries {
                    id: format!("{instance_id}_basis"),
                    label: format!("EMA {ema_p}"),
                    style: SeriesStyle::Line {
                        color: "#fbbf24".to_string(),
                        width: 1,
                        dashed: false,
                    },
                    points: basis_pts,
                },
                IndicatorSeries {
                    id: format!("{instance_id}_lower"),
                    label: "Lower ATR".to_string(),
                    style: SeriesStyle::Line {
                        color: "#f59e0b".to_string(),
                        width: 1,
                        dashed: true,
                    },
                    points: lower_pts,
                },
            ],
        })
    }
}

/// Compute strictly causal Wilder-smoothed Average True Range (`ATR`) over `bars`.
///
/// Indices `0..period - 1` return `None`; index `period - 1` is seeded with the simple arithmetic
/// mean of the first `period` True Range values, and indices `>= period` apply Wilder's `1 / period`
/// RMA smoothing.
pub fn compute_wilder_atr(bars: &[OhlcvBar], period: usize) -> Vec<Option<f64>> {
    let n = bars.len();
    let mut out = vec![None; n];
    if period == 0 || n < period {
        return out;
    }

    // True Range accounts for overnight/inter-bar gaps against `bars[i - 1].close`.
    let mut tr = Vec::with_capacity(n);
    for i in 0..n {
        let hl = bars[i].high - bars[i].low;
        if i == 0 {
            tr.push(hl);
        } else {
            let prev_c = bars[i - 1].close;
            let hc = (bars[i].high - prev_c).abs();
            let lc = (bars[i].low - prev_c).abs();
            tr.push(hl.max(hc).max(lc));
        }
    }

    // Seed Wilder's RMA with the first `period` True Range observations, then update recursively.
    let mut atr = tr[0..period].iter().sum::<f64>() / (period as f64);
    out[period - 1] = Some(atr);
    let pf = period as f64;
    for i in period..n {
        atr = ((atr * (pf - 1.0)) + tr[i]) / pf;
        out[i] = Some(atr);
    }
    out
}
