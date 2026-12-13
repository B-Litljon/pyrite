//! Wilder-smoothed Relative Strength Index (`RSI`, `0..=100`) momentum oscillator.
//!
//! # Plain-English Role
//! `rsi` measures the speed and balance of recent upward vs downward closing-price changes on a bounded
//! `0..=100` scale. Sub-pane charts display configurable `oversold`, `50.0`, and `overbought` reference
//! guides, while DSL strategies and feature exports consume its single causal trace for momentum filters
//! and mean-reversion triggers.
//!
//! # Exact Mechanism
//! 1. Computes `period` close-to-close differences across bars `1..=period` (emitting `None` for indices
//!    `0..period`) to seed initial `avg_gain` and `avg_loss` at bar index `period`.
//! 2. Updates subsequent bars (`i > period`) via Wilder's RMA recurrence:
//!    `avg_gain = (avg_gain * (period - 1) + gain) / period` (and identically for `avg_loss`).
//! 3. Maps `(avg_gain, avg_loss)` to `100 - 100 / (1 + avg_gain / avg_loss)`, returning `50.0` when both
//!    gains and losses vanish (flat market) and `100.0` when `avg_loss == 0` with positive gain.

use super::{
    param_f64, param_i64, Indicator, IndicatorOutput, IndicatorPlacement, IndicatorPoint,
    IndicatorSeries, ParamSchema, ParamType, SeriesStyle,
};
use crate::vault::OhlcvBar;
use anyhow::Result;
use serde_json::{json, Value};

/// Sub-pane oscillator computing J. Welles Wilder's classic Relative Strength Index.
pub struct RsiIndicator;

impl Indicator for RsiIndicator {
    fn id(&self) -> &str {
        "rsi"
    }

    fn name(&self) -> &str {
        "RSI"
    }

    fn description(&self) -> &str {
        "Wilder-smoothed Relative Strength Index oscillator (0..100)."
    }

    fn placement(&self) -> IndicatorPlacement {
        IndicatorPlacement::SubPane
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        vec![
            ParamSchema {
                key: "period".to_string(),
                label: "Period".to_string(),
                description: "Wilder smoothing lookback".to_string(),
                param_type: ParamType::Int {
                    min: 2,
                    max: 100,
                    step: 1,
                },
                default_value: json!(14),
            },
            ParamSchema {
                key: "overbought".to_string(),
                label: "Overbought".to_string(),
                description: "Upper reference band".to_string(),
                param_type: ParamType::Float {
                    min: 50.0,
                    max: 95.0,
                    step: 1.0,
                },
                default_value: json!(70.0),
            },
            ParamSchema {
                key: "oversold".to_string(),
                label: "Oversold".to_string(),
                description: "Lower reference band".to_string(),
                param_type: ParamType::Float {
                    min: 5.0,
                    max: 50.0,
                    step: 1.0,
                },
                default_value: json!(30.0),
            },
        ]
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let period = param_i64(params, "period", 14, 2, 100) as usize;
        let overbought = param_f64(params, "overbought", 70.0, 50.0, 95.0);
        let oversold = param_f64(params, "oversold", 30.0, 5.0, 50.0);

        let n = bars.len();
        let mut points = Vec::with_capacity(n);

        // `period` close-to-close changes require at least `period + 1` bars (`0..=period`).
        if n <= period {
            for b in bars {
                points.push(IndicatorPoint {
                    time: b.time,
                    value: None,
                    color: None,
                });
            }
        } else {
            let mut avg_gain = 0.0;
            let mut avg_loss = 0.0;
            points.push(IndicatorPoint {
                time: bars[0].time,
                value: None,
                color: None,
            });
            for i in 1..=period {
                let diff = bars[i].close - bars[i - 1].close;
                if diff > 0.0 {
                    avg_gain += diff;
                } else {
                    avg_loss += -diff;
                }
                if i < period {
                    points.push(IndicatorPoint {
                        time: bars[i].time,
                        value: None,
                        color: None,
                    });
                }
            }
            let pf = period as f64;
            avg_gain /= pf;
            avg_loss /= pf;

            // Avoid `0/0` NaNs on synthetic flat bars (`50.0`) or monotonic uptrends (`100.0`).
            let rsi_val = |g: f64, l: f64| -> f64 {
                if l <= 1e-15 {
                    if g <= 1e-15 {
                        50.0
                    } else {
                        100.0
                    }
                } else {
                    100.0 - (100.0 / (1.0 + g / l))
                }
            };

            points.push(IndicatorPoint {
                time: bars[period].time,
                value: Some(rsi_val(avg_gain, avg_loss)),
                color: None,
            });

            // Apply Wilder's `1 / period` exponential smoothing for all subsequent bars.
            for i in (period + 1)..n {
                let diff = bars[i].close - bars[i - 1].close;
                let gain = diff.max(0.0);
                let loss = (-diff).max(0.0);
                avg_gain = ((avg_gain * (pf - 1.0)) + gain) / pf;
                avg_loss = ((avg_loss * (pf - 1.0)) + loss) / pf;
                points.push(IndicatorPoint {
                    time: bars[i].time,
                    value: Some(rsi_val(avg_gain, avg_loss)),
                    color: None,
                });
            }
        }

        Ok(IndicatorOutput {
            indicator_id: self.id().to_string(),
            instance_id: instance_id.to_string(),
            title: format!("RSI ({period})"),
            placement: self.placement(),
            reference_lines: vec![oversold, 50.0, overbought],
            series: vec![IndicatorSeries {
                id: format!("{instance_id}_rsi"),
                label: format!("RSI {period}"),
                style: SeriesStyle::Line {
                    color: "#a78bfa".to_string(),
                    width: 2,
                    dashed: false,
                },
                points,
            }],
        })
    }
}
