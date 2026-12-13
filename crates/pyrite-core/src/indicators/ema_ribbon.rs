//! Multi-period causal Exponential Moving Average (EMA) trend ribbon overlay.
//!
//! # Plain-English Role
//! `ema_ribbon` plots a fan of `2..=8` stacked EMAs on top of price candles so traders and researchers
//! can see multi-horizon trend alignment, momentum expansion, and moving-average compression at a glance,
//! or reference individual ribbon lines by `series_index` inside DSL rules and feature exports.
//!
//! # Exact Mechanism
//! Generates `count` arithmetically spaced periods `period_k = fast_period + k * period_step`
//! (`k in 0..count`), evaluates each strictly causally via `compute_ema_series`, and assigns colors
//! across a cool-cyan-to-warm-orange `RIBBON_PALETTE` with a thicker lead trace (`width = 2`) on the
//! fastest EMA.

use super::{
    compute_ema_series, param_i64, Indicator, IndicatorOutput, IndicatorPlacement, IndicatorPoint,
    IndicatorSeries, ParamSchema, ParamType, SeriesStyle,
};
use crate::vault::OhlcvBar;
use anyhow::Result;
use serde_json::{json, Value};

/// Price-overlay indicator emitting a fan of `count` arithmetically spaced causal EMAs.
pub struct EmaRibbonIndicator;

/// 8-step cool-to-warm hex color gradient mapping fast (`idx = 0`) through slow (`idx = 7`) ribbon EMAs.
const RIBBON_PALETTE: [&str; 8] = [
    "#38bdf8", "#60a5fa", "#818cf8", "#a78bfa", "#c084fc", "#e879f9", "#fb7185", "#fb923c",
];

impl Indicator for EmaRibbonIndicator {
    fn id(&self) -> &str {
        "ema_ribbon"
    }

    fn name(&self) -> &str {
        "EMA Ribbon"
    }

    fn description(&self) -> &str {
        "Causal multi-period exponential moving average ribbon for trend structure."
    }

    fn placement(&self) -> IndicatorPlacement {
        IndicatorPlacement::PriceOverlay
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        vec![
            ParamSchema {
                key: "count".to_string(),
                label: "Ribbon Lines".to_string(),
                description: "Number of stacked EMAs in the ribbon".to_string(),
                param_type: ParamType::Int {
                    min: 2,
                    max: 8,
                    step: 1,
                },
                default_value: json!(5),
            },
            ParamSchema {
                key: "fast_period".to_string(),
                label: "Fast Period".to_string(),
                description: "Period of the fastest EMA".to_string(),
                param_type: ParamType::Int {
                    min: 3,
                    max: 100,
                    step: 1,
                },
                default_value: json!(8),
            },
            ParamSchema {
                key: "period_step".to_string(),
                label: "Period Step".to_string(),
                description: "Bar increment between adjacent ribbon EMAs".to_string(),
                param_type: ParamType::Int {
                    min: 2,
                    max: 50,
                    step: 1,
                },
                default_value: json!(13),
            },
        ]
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let count = param_i64(params, "count", 5, 2, 8) as usize;
        let fast = param_i64(params, "fast_period", 8, 3, 100) as usize;
        let step = param_i64(params, "period_step", 13, 2, 50) as usize;

        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let mut series = Vec::with_capacity(count);

        // Build each ribbon strand in ascending period order (`fast`, `fast + step`, ...).
        for idx in 0..count {
            let period = fast + idx * step;
            let vals = compute_ema_series(&closes, period);
            let points = bars
                .iter()
                .zip(vals)
                .map(|(b, v)| IndicatorPoint {
                    time: b.time,
                    value: v,
                    color: None,
                })
                .collect();

            series.push(IndicatorSeries {
                id: format!("{instance_id}_ema_{period}"),
                label: format!("EMA {period}"),
                style: SeriesStyle::Line {
                    color: RIBBON_PALETTE[idx % RIBBON_PALETTE.len()].to_string(),
                    width: if idx == 0 { 2 } else { 1 },
                    dashed: false,
                },
                points,
            });
        }

        let slow = fast + (count - 1) * step;
        Ok(IndicatorOutput {
            indicator_id: self.id().to_string(),
            instance_id: instance_id.to_string(),
            title: format!("EMA Ribbon ({fast}..{slow})"),
            placement: self.placement(),
            reference_lines: Vec::new(),
            series,
        })
    }
}
