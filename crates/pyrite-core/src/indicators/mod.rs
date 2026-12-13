//! Unified causal technical indicator trait, registry, parameter schemas, and moving-average primitives.
//!
//! # Plain-English Role
//! Pyrite serves the exact same causal indicators across three consumers: the React chart workbench,
//! the JSON rule-based strategy DSL, and the IS Parquet feature exporter ("Single Feature Truth").
//! This module defines the shared `Indicator` contract and `IndicatorRegistry` that catalogs up to
//! 167 causal indicators—combining native Rust overlays/oscillators, `build-A-bot` microstructure
//! and volatility-regime feature suites, and dynamically reflected C TA-Lib indicators.
//!
//! # Exact Mechanism
//! - Every indicator implements `Indicator`, declaring typed `ParamSchema` metadata (bounds, step,
//!   default value), chart `IndicatorPlacement` (`PriceOverlay` vs `SubPane`), and a strictly causal
//!   `compute(&[OhlcvBar], ...)` evaluator where output index `t` depends only on bars `0..=t`.
//! - Warm-up bars prior to an indicator's lookback horizon are represented as `IndicatorPoint { value: None }`,
//!   keeping every output series length-aligned (`1:1`) with the input `bars` slice.
//! - `IndicatorRegistry::with_defaults` registers the 5 Pyrite Core starter indicators, 4 `build-A-bot`
//!   custom feature families, and all native C TA-Lib indicators discovered via `talib_ffi`.

/// Causal EMA centerline with Wilder ATR upper and lower volatility bands.
pub mod atr_bands;
/// Pure-Rust ports of `build-A-bot` V3 and Lab microstructure, volatility term structure, and regime autocorrelation features.
pub mod bab_features;
/// Multi-period exponential moving average trend ribbon overlay.
pub mod ema_ribbon;
/// Wilder-smoothed Relative Strength Index (`0..=100`) momentum oscillator.
pub mod rsi;
/// Runtime `dlopen` FFI reflection wrapper exposing native C TA-Lib functions without compile-time link breakage.
pub mod talib_ffi;
/// Short-vs-long annualized realized volatility (%) and stress-regime spread indicator.
pub mod vol_regime;
/// Causal Anchored VWAP from an ISO date or bar index with volume-weighted standard deviation bands.
pub mod vwap_anchored;

use crate::vault::OhlcvBar;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

/// Typed domain constraint for an indicator or strategy configuration parameter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParamType {
    /// Bounded integer slider/stepper (`min..=max` with UI increment `step`).
    Int { min: i64, max: i64, step: i64 },
    /// Bounded floating-point slider/stepper (`min..=max` with UI increment `step`).
    Float { min: f64, max: f64, step: f64 },
    /// Free-form text input with UI hint `placeholder` (e.g. `"YYYY-MM-DD"`).
    String { placeholder: String },
    /// Boolean toggle parameter.
    Bool,
}

/// Self-describing metadata for a single configurable indicator or strategy parameter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamSchema {
    /// JSON object key used when passing parameter overrides.
    pub key: String,
    /// Short human-readable label rendered in the workbench UI.
    pub label: String,
    /// Concise explanation of what the parameter controls.
    pub description: String,
    /// Type and legal UI range for the parameter.
    pub param_type: ParamType,
    /// Default JSON value used when the caller omits `key`.
    pub default_value: Value,
}

/// Target chart pane where an indicator's output series should be rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndicatorPlacement {
    /// Plotted directly on top of the main candlestick price pane (e.g. EMAs, Bollinger/ATR bands, AVWAP).
    PriceOverlay,
    /// Plotted in a dedicated oscillator/feature sub-pane below price (e.g. RSI, MACD, Vol Regime).
    SubPane,
}

/// Visual rendering style for a single `IndicatorSeries` in Lightweight Charts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SeriesStyle {
    /// Continuous polyline trace with hex `color`, stroke `width`, and optional `dashed` pattern.
    Line {
        color: String,
        width: u8,
        dashed: bool,
    },
    /// Vertical bar histogram around zero with positive `up_color` and negative `down_color`.
    Histogram {
        up_color: String,
        down_color: String,
    },
}

/// Single timestamped sample of an indicator output trace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorPoint {
    /// Bar timestamp in UTC Unix epoch seconds (aligned `1:1` with `OhlcvBar::time`).
    pub time: i64,
    /// Computed causal indicator value, or `None` during initial lookback warm-up / non-finite bars.
    pub value: Option<f64>,
    /// Optional per-bar hex color override (used by multi-state regime histograms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
}

/// Named, styled time-series trace emitted by an `Indicator` (one indicator may emit multiple series, e.g. Upper/Basis/Lower bands).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorSeries {
    /// Unique series identifier scoped to the indicator instance (`<instance_id>_<suffix>`).
    pub id: String,
    /// Human-readable legend label (also slugified into `feat__*` column names during Parquet export).
    pub label: String,
    /// Visual chart style (`Line` or `Histogram`).
    pub style: SeriesStyle,
    /// Chronological data points aligned `1:1` with the input `OhlcvBar` slice.
    pub points: Vec<IndicatorPoint>,
}

/// Complete computed result for one parameterized indicator instance over a bar slice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorOutput {
    /// Canonical registry ID of the indicator (e.g. `"rsi"`, `"talib_bbands"`).
    pub indicator_id: String,
    /// Caller-assigned instance identifier distinguishing multiple copies of the same indicator.
    pub instance_id: String,
    /// Formatted display title summarizing active parameter values (e.g. `"RSI (14)"`).
    pub title: String,
    /// Chart pane placement (`PriceOverlay` or `SubPane`).
    pub placement: IndicatorPlacement,
    /// Horizontal guide levels drawn on `SubPane` charts (e.g. `[30.0, 50.0, 70.0]` for RSI).
    pub reference_lines: Vec<f64>,
    /// One or more output traces computed causally on the input bars.
    pub series: Vec<IndicatorSeries>,
}

/// Serializable catalog descriptor advertising a registered indicator and its parameter schema to UI and MCP clients.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorCatalogEntry {
    /// Unique registry lookup key (e.g. `"ema_ribbon"`, `"bab_vol_term_structure"`, `"talib_macd"`).
    pub id: String,
    /// Human-readable indicator name.
    pub name: String,
    /// Grouping category (e.g. `"Pyrite Core"`, `"build-A-bot Lab Features"`, `"TA-Lib: Momentum Indicators"`).
    pub category: String,
    /// Summary of the indicator's formula and purpose.
    pub description: String,
    /// Default chart placement (`PriceOverlay` or `SubPane`).
    pub placement: IndicatorPlacement,
    /// Ordered list of configurable parameters accepted by `compute`.
    pub param_schema: Vec<ParamSchema>,
}

/// Request payload specifying an indicator and parameter overrides to evaluate or export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndicatorInstanceRequest {
    /// Caller-chosen instance handle used to namespace output series and exported `feat__*` columns.
    pub instance_id: String,
    /// Target `Indicator::id` registered in `IndicatorRegistry`.
    pub indicator_id: String,
    /// Optional JSON object of parameter key-value overrides (missing keys fall back to schema defaults).
    #[serde(default)]
    pub params: Value,
}

/// Core contract implemented by every native Rust and FFI-backed causal technical indicator in Pyrite.
///
/// Implementations **must** be strictly causal: for any prefix `k`, `compute(&bars[..k], ...)` must
/// produce identical values on `0..k` to `compute(bars, ...)` (zero forward lookahead).
pub trait Indicator: Send + Sync {
    /// Unique stable snake_case identifier used in API requests, DSL specs, and feature exports.
    fn id(&self) -> &str;
    /// Human-readable display name.
    fn name(&self) -> &str;
    /// UI catalog grouping label (defaults to `"Pyrite Core"`).
    fn category(&self) -> &str {
        "Pyrite Core"
    }
    /// Short description of the indicator and its outputs.
    fn description(&self) -> &str;
    /// Whether this indicator overlays price candles or renders in a separate sub-pane.
    fn placement(&self) -> IndicatorPlacement;
    /// Parameter schema list driving UI controls and default values.
    fn param_schema(&self) -> Vec<ParamSchema>;
    /// Causally evaluate the indicator over `bars` using `params` overrides.
    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput>;
}

/// Deterministic, thread-safe registry of all causal indicators available in Pyrite.
#[derive(Clone)]
pub struct IndicatorRegistry {
    /// Insertion-ordered indicator IDs so `catalog()` returns a stable UI ordering.
    order: Vec<String>,
    /// Fast `indicator_id -> Arc<dyn Indicator>` lookup table.
    map: HashMap<String, Arc<dyn Indicator>>,
}

impl Default for IndicatorRegistry {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl IndicatorRegistry {
    /// Construct the full default indicator registry (Pyrite Core + `build-A-bot` Lab suites + dynamic C TA-Lib).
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

    /// Insert or replace an indicator in the registry while preserving first-seen catalog order.
    pub fn register(&mut self, indicator: Arc<dyn Indicator>) {
        let id = indicator.id().to_string();
        if !self.map.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.map.insert(id, indicator);
    }

    /// Return metadata and parameter schemas for every registered indicator in deterministic registration order.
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

    /// Evaluate a single `IndicatorInstanceRequest` causally over `bars`.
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

    /// Evaluate a batch of `IndicatorInstanceRequest` items sequentially over the same `bars` slice.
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

/// Extract an integer parameter `key` from JSON `params` (accepting rounded floats), falling back to `default` and clamping to `[min, max]`.
pub(crate) fn param_i64(params: &Value, key: &str, default: i64, min: i64, max: i64) -> i64 {
    let raw = params
        .get(key)
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
        .unwrap_or(default);
    raw.clamp(min, max)
}

/// Extract a finite `f64` parameter `key` from JSON `params` (accepting integers), falling back to `default` and clamping to `[min, max]`.
pub(crate) fn param_f64(params: &Value, key: &str, default: f64, min: f64, max: f64) -> f64 {
    let raw = params
        .get(key)
        .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|i| i as f64)))
        .filter(|v| v.is_finite())
        .unwrap_or(default);
    raw.clamp(min, max)
}

/// Extract a trimmed string parameter `key` from JSON `params`, falling back to `default`.
pub(crate) fn param_str(params: &Value, key: &str, default: &str) -> String {
    params
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or(default)
        .trim()
        .to_string()
}

/// Compute a strictly causal SMA-seeded Exponential Moving Average (`alpha = 2 / (period + 1)`), emitting `None` for indices `< period - 1`.
pub(crate) fn compute_ema_series(closes: &[f64], period: usize) -> Vec<Option<f64>> {
    let n = closes.len();
    let mut out = vec![None; n];
    if period == 0 || n < period {
        return out;
    }
    let alpha = 2.0 / (period as f64 + 1.0);
    // Seed the first valid EMA value at `period - 1` with the unweighted arithmetic mean of `closes[0..period]`
    // (matching standard TA-Lib SMA-seeded EMA initialization with zero lookahead).
    let init: f64 = closes[0..period].iter().sum::<f64>() / (period as f64);
    let mut ema = init;
    out[period - 1] = Some(ema);
    for i in period..n {
        ema = alpha * closes[i] + (1.0 - alpha) * ema;
        out[i] = Some(ema);
    }
    out
}

/// Compute a strictly causal Simple Moving Average in `O(n)` running-sum time, emitting `None` for indices `< period - 1`.
pub(crate) fn compute_sma_series(vals: &[f64], period: usize) -> Vec<Option<f64>> {
    let n = vals.len();
    let mut out = vec![None; n];
    if period == 0 || n < period {
        return out;
    }
    let mut sum = 0.0;
    for i in 0..n {
        sum += vals[i];
        // Subtract the element that just slid out of the trailing `period`-bar window.
        if i >= period {
            sum -= vals[i - period];
        }
        if i + 1 >= period {
            out[i] = Some(sum / (period as f64));
        }
    }
    out
}
