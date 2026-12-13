//! Causal Anchored Volume-Weighted Average Price (`AVWAP`) with volume-weighted standard deviation bands.
//!
//! # Plain-English Role
//! `vwap_anchored` tracks the average price paid per unit of volume starting from a user-chosen anchor
//! date (such as a macro regime shift or cycle low) or a fixed bar offset from the start of the series,
//! optionally framing it with `+/- band_mult * sigma` dispersion envelopes on the price chart.
//!
//! # Exact Mechanism
//! 1. Resolves `anchor_idx` as the first bar with `time >= parse_date_to_ms_start(anchor_date) / 1000`,
//!    or `anchor_offset_bars` when `anchor_date` is blank. All bars `< anchor_idx` emit `None`.
//! 2. From `anchor_idx` onward, accumulates typical price `TP = (high + low + close) / 3` weighted by
//!    bar volume (falling back to unit weight `1.0` on zero-volume spot FX / index datasets so AVWAP
//!    degrades gracefully to anchored TWAP rather than dividing by zero).
//! 3. Computes `vwap = sum(TP * V) / sum(V)` and single-pass volume-weighted variance
//!    `max(0, sum(TP^2 * V) / sum(V) - vwap^2)` in `O(n)` causal time.

use super::{
    param_f64, param_i64, param_str, Indicator, IndicatorOutput, IndicatorPlacement, IndicatorPoint,
    IndicatorSeries, ParamSchema, ParamType, SeriesStyle,
};
use crate::vault::{parse_date_to_ms_start, OhlcvBar};
use anyhow::Result;
use serde_json::{json, Value};

/// Price-overlay indicator computing causal Anchored VWAP and optional volume-weighted stdev bands.
pub struct AnchoredVwapIndicator;

impl Indicator for AnchoredVwapIndicator {
    fn id(&self) -> &str {
        "vwap_anchored"
    }

    fn name(&self) -> &str {
        "Anchored VWAP"
    }

    fn description(&self) -> &str {
        "Causal Anchored VWAP from a chosen anchor date or bar offset with stdev bands."
    }

    fn placement(&self) -> IndicatorPlacement {
        IndicatorPlacement::PriceOverlay
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        vec![
            ParamSchema {
                key: "anchor_date".to_string(),
                label: "Anchor Date".to_string(),
                description: "ISO date YYYY-MM-DD (blank uses Anchor Offset)".to_string(),
                param_type: ParamType::String {
                    placeholder: "YYYY-MM-DD".to_string(),
                },
                default_value: json!(""),
            },
            ParamSchema {
                key: "anchor_offset_bars".to_string(),
                label: "Anchor Bar Offset".to_string(),
                description: "Bar index from start if Anchor Date is blank".to_string(),
                param_type: ParamType::Int {
                    min: 0,
                    max: 5000,
                    step: 10,
                },
                default_value: json!(0),
            },
            ParamSchema {
                key: "band_mult".to_string(),
                label: "StDev Band Mult".to_string(),
                description: "Volume-weighted stdev envelope multiplier (0 disables bands)"
                    .to_string(),
                param_type: ParamType::Float {
                    min: 0.0,
                    max: 4.0,
                    step: 0.25,
                },
                default_value: json!(1.5),
            },
        ]
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let anchor_date = param_str(params, "anchor_date", "");
        let offset_bars = param_i64(params, "anchor_offset_bars", 0, 0, 5000) as usize;
        let band_mult = param_f64(params, "band_mult", 1.5, 0.0, 4.0);

        let anchor_sec = if !anchor_date.is_empty() {
            parse_date_to_ms_start(&anchor_date).map(|ms| ms / 1000)
        } else {
            None
        };

        // Locate the anchor bar causally; if `anchor_date` lies beyond the loaded IS window, `anchor_idx == bars.len()` emits all `None`.
        let anchor_idx = if let Some(asec) = anchor_sec {
            bars.iter()
                .position(|b| b.time >= asec)
                .unwrap_or(bars.len())
        } else {
            offset_bars.min(bars.len())
        };

        let mut vwap_pts = Vec::with_capacity(bars.len());
        let mut upper_pts = Vec::with_capacity(bars.len());
        let mut lower_pts = Vec::with_capacity(bars.len());

        let mut cum_pv = 0.0;
        let mut cum_p2v = 0.0;
        let mut cum_v = 0.0;

        for (i, b) in bars.iter().enumerate() {
            if i < anchor_idx {
                vwap_pts.push(IndicatorPoint {
                    time: b.time,
                    value: None,
                    color: None,
                });
                upper_pts.push(IndicatorPoint {
                    time: b.time,
                    value: None,
                    color: None,
                });
                lower_pts.push(IndicatorPoint {
                    time: b.time,
                    value: None,
                    color: None,
                });
                continue;
            }

            let tp = (b.high + b.low + b.close) / 3.0;
            // Use equal unit weights (`1.0`) when volume is zero/missing (e.g. G10 spot FX vaults).
            let vol = if b.volume.is_finite() && b.volume > 0.0 {
                b.volume
            } else {
                1.0
            };
            cum_pv += tp * vol;
            cum_p2v += tp * tp * vol;
            cum_v += vol;

            let vwap = cum_pv / cum_v;
            // Clamp `E[TP^2] - E[TP]^2` at `>= 0.0` to guard against tiny negative f64 rounding on flat bars.
            let var = ((cum_p2v / cum_v) - vwap * vwap).max(0.0);
            let sd = var.sqrt();

            vwap_pts.push(IndicatorPoint {
                time: b.time,
                value: Some(vwap),
                color: None,
            });
            if band_mult > 0.0 {
                upper_pts.push(IndicatorPoint {
                    time: b.time,
                    value: Some(vwap + band_mult * sd),
                    color: None,
                });
                lower_pts.push(IndicatorPoint {
                    time: b.time,
                    value: Some(vwap - band_mult * sd),
                    color: None,
                });
            }
        }

        let mut series = vec![IndicatorSeries {
            id: format!("{instance_id}_vwap"),
            label: "AVWAP".to_string(),
            style: SeriesStyle::Line {
                color: "#22d3ee".to_string(),
                width: 2,
                dashed: false,
            },
            points: vwap_pts,
        }];

        if band_mult > 0.0 {
            series.push(IndicatorSeries {
                id: format!("{instance_id}_vwap_upper"),
                label: format!("AVWAP +{band_mult:.2}σ"),
                style: SeriesStyle::Line {
                    color: "#06b6d4".to_string(),
                    width: 1,
                    dashed: true,
                },
                points: upper_pts,
            });
            series.push(IndicatorSeries {
                id: format!("{instance_id}_vwap_lower"),
                label: format!("AVWAP -{band_mult:.2}σ"),
                style: SeriesStyle::Line {
                    color: "#06b6d4".to_string(),
                    width: 1,
                    dashed: true,
                },
                points: lower_pts,
            });
        }

        let anchor_label = if !anchor_date.is_empty() {
            anchor_date
        } else {
            format!("bar {offset_bars}")
        };

        Ok(IndicatorOutput {
            indicator_id: self.id().to_string(),
            instance_id: instance_id.to_string(),
            title: format!("Anchored VWAP ({anchor_label})"),
            placement: self.placement(),
            reference_lines: Vec::new(),
            series,
        })
    }
}
