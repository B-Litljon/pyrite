pub mod atr_bands;
pub mod bab_features;
pub mod ema_ribbon;
pub mod rsi;
pub mod talib_ffi;
pub mod vol_regime;
pub mod vwap_anchored;

use crate::vault::OhlcvBar;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParamType {
    Int { min: i64, max: i64, step: i64 },
    Float { min: f64, max: f64, step: f64 },
    String { placeholder: String },
    Bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamSchema {
    pub key: String,
    pub label: String,
    pub description: String,
    pub param_type: ParamType,
    pub default_value: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndicatorPlacement {
    PriceOverlay,
    SubPane,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SeriesStyle {
    Line {
        color: String,
        width: u8,
        dashed: bool,
    },
    Histogram {
        up_color: String,
        down_color: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorPoint {
    pub time: i64,
    pub value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorSeries {
    pub id: String,
    pub label: String,
    pub style: SeriesStyle,
    pub points: Vec<IndicatorPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorOutput {
    pub indicator_id: String,
    pub instance_id: String,
    pub title: String,
    pub placement: IndicatorPlacement,
    pub reference_lines: Vec<f64>,
    pub series: Vec<IndicatorSeries>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorCatalogEntry {
    pub id: String,
    pub name: String,
    pub category: String,
    pub description: String,
    pub placement: IndicatorPlacement,
    pub param_schema: Vec<ParamSchema>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorInstanceRequest {
    pub instance_id: String,
    pub indicator_id: String,
    #[serde(default)]
    pub params: Value,
}

pub trait Indicator: Send + Sync {
    fn id(&self) -> &str;
    fn name(&self) -> &str;
    fn category(&self) -> &str {
        "Pyrite Core"
    }
    fn description(&self) -> &str;
    fn placement(&self) -> IndicatorPlacement;
    fn param_schema(&self) -> Vec<ParamSchema>;
    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput>;
}

#[derive(Clone)]
pub struct IndicatorRegistry {
    order: Vec<String>,
    map: HashMap<String, Arc<dyn Indicator>>,
}

impl Default for IndicatorRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl IndicatorRegistry {
    pub fn with_defaults() -> Self {
        let mut reg = Self {
            order: Vec::new(),
            map: HashMap::new(),
        };
        // 1. Pyrite Core starter indicators
        reg.register(Arc::new(ema_ribbon::EmaRibbonIndicator));
        reg.register(Arc::new(atr_bands::AtrBandsIndicator));
        reg.register(Arc::new(rsi::RsiIndicator));
        reg.register(Arc::new(vol_regime::VolRegimeIndicator));
        reg.register(Arc::new(vwap_anchored::AnchoredVwapIndicator));

        // 2. build-A-bot custom non-TA-Lib lab & V3 feature families
        reg.register(Arc::new(bab_features::BabV3MicrostructureIndicator));
        reg.register(Arc::new(bab_features::BabLabMicrostructureIndicator));
        reg.register(Arc::new(bab_features::BabVolTermStructureIndicator));
        reg.register(Arc::new(bab_features::BabRegimeAutocorrIndicator));

        // 3. Full native C TA-Lib catalog (dynamically loaded from libta_lib.so if installed)
        for ta_ind in talib_ffi::discover_talib_indicators() {
            reg.register(ta_ind);
        }

        reg
    }

    pub fn register(&mut self, indicator: Arc<dyn Indicator>) {
        let id = indicator.id().to_string();
        if !self.map.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.map.insert(id, indicator);
    }

    pub fn catalog(&self) -> Vec<IndicatorCatalogEntry> {
        self.order
            .iter()
            .filter_map(|id| self.map.get(id))
            .map(|ind| IndicatorCatalogEntry {
                id: ind.id().to_string(),
                name: ind.name().to_string(),
                category: ind.category().to_string(),
                description: ind.description().to_string(),
                placement: ind.placement(),
                param_schema: ind.param_schema(),
            })
            .collect()
    }

    pub fn compute_instance(
        &self,
        bars: &[OhlcvBar],
        req: &IndicatorInstanceRequest,
    ) -> Result<IndicatorOutput> {
        let ind = self
            .map
            .get(&req.indicator_id)
            .ok_or_else(|| anyhow!("Unknown indicator_id '{}'", req.indicator_id))?;
        ind.compute(bars, &req.instance_id, &req.params)
    }

    pub fn compute_many(
        &self,
        bars: &[OhlcvBar],
        requests: &[IndicatorInstanceRequest],
    ) -> Result<Vec<IndicatorOutput>> {
        let mut outputs = Vec::with_capacity(requests.len());
        for req in requests {
            outputs.push(self.compute_instance(bars, req)?);
        }
        Ok(outputs)
    }
}

pub(crate) fn param_i64(params: &Value, key: &str, default: i64, min: i64, max: i64) -> i64 {
    let raw = params
        .get(key)
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
        .unwrap_or(default);
    raw.clamp(min, max)
}

pub(crate) fn param_f64(params: &Value, key: &str, default: f64, min: f64, max: f64) -> f64 {
    let raw = params
        .get(key)
        .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|i| i as f64)))
        .filter(|v| v.is_finite())
        .unwrap_or(default);
    raw.clamp(min, max)
}

pub(crate) fn param_str(params: &Value, key: &str, default: &str) -> String {
    params
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or(default)
        .trim()
        .to_string()
}

pub(crate) fn compute_ema_series(closes: &[f64], period: usize) -> Vec<Option<f64>> {
    let n = closes.len();
    let mut out = vec![None; n];
    if period == 0 || n < period {
        return out;
    }
    let alpha = 2.0 / (period as f64 + 1.0);
    let init: f64 = closes[0..period].iter().sum::<f64>() / (period as f64);
    let mut ema = init;
    out[period - 1] = Some(ema);
    for i in period..n {
        ema = alpha * closes[i] + (1.0 - alpha) * ema;
        out[i] = Some(ema);
    }
    out
}

pub(crate) fn compute_sma_series(vals: &[f64], period: usize) -> Vec<Option<f64>> {
    let n = vals.len();
    let mut out = vec![None; n];
    if period == 0 || n < period {
        return out;
    }
    let mut sum = 0.0;
    for i in 0..n {
        sum += vals[i];
        if i >= period {
            sum -= vals[i - period];
        }
        if i + 1 >= period {
            out[i] = Some(sum / (period as f64));
        }
    }
    out
}
