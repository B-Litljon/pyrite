use super::{
    compute_ema_series, param_i64, Indicator, IndicatorOutput, IndicatorPlacement, IndicatorPoint,
    IndicatorSeries, ParamSchema, ParamType, SeriesStyle,
};
use crate::vault::OhlcvBar;
use anyhow::Result;
use serde_json::{json, Value};

pub struct EmaRibbonIndicator;

const RIBBON_PALETTE: [&str; 8] = [
    "#38bdf8", "#60a5fa", "#818cf8", "#a78bfa", "#c084fc", "#e879f9", "#fb7185", "#fb923c",
];

impl Indicator for EmaRibbonIndicator {
    fn id(&self) -> &'static str {
        "ema_ribbon"
    }

    fn name(&self) -> &'static str {
        "EMA Ribbon"
    }

    fn description(&self) -> &'static str {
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

        for idx in 0..count {
            let period = fast + idx * step;
            let vals = compute_ema_series(&closes, period);
            let points = bars
                .iter()
                .zip(vals.into_iter())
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
