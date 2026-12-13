//! Declarative JSON rule-based strategy DSL, static validator, and pure-Rust causal compiler.
//!
//! # Plain-English Role
//! Researchers and MCP agents often want to test custom multi-indicator trading hypotheses (such as
//! "buy when fast EMA crosses above slow EMA while RSI > 50 and Kaufman Efficiency Ratio > 0.35,
//! then trail a 2.5x Wilder ATR stop") without writing or compiling new Rust crates or executing
//! untrusted Python scripts. This module defines a declarative JSON rule schema (`DslStrategySpec`),
//! statically validates it against `IndicatorRegistry`, and compiles it directly into a strictly
//! causal pure-Rust `Strategy` (`DslCompiledStrategy`) subject to all 7 Pyrite kill gates.
//!
//! # Exact Mechanism
//! 1. **Validation (`validate_dsl_spec`)**: Rejects empty names, missing entry rules, out-of-range
//!    position sizing (`0.05..=1.0`), fantasy zero-cost friction (`slippage_bps + commission_bps <= 0`),
//!    unknown `indicator_id` references, duplicate indicator aliases, invalid OHLCV field names, and
//!    non-finite constants.
//! 2. **Causal Evaluation (`DslCompiledStrategy::generate_symbol_weights`)**: Precomputes every
//!    aliased indicator once on the IS bar slice via `IndicatorRegistry::compute_instance` (selecting
//!    multi-trace outputs via `series_index`), computes `compute_wilder_atr` for stop/target sizing,
//!    and steps bar-by-bar (`t in 1..n`):
//!    - Active positions increment `bars_held`, ratchet trailing ATR stops monotonically in the trade's
//!      favor, and exit when *any* (`OR`) stop-loss, take-profit, `max_holding_bars` time limit, or
//!      `exit_long` / `exit_short` condition fires.
//!    - Flat bars enter when *all* (`AND`) `entry_long` (or `entry_short` when `allow_short == true`)
//!      conditions hold at bar `t`. `CrossesAbove` and `CrossesBelow` inspect only `(t - 1, t)` and
//!      evaluate to `false` whenever either bar is still in indicator warm-up (`None`).
//! 3. **Overfitting Audit Exposure (`meta`)**: Exposes `atr_stop_mult` and `position_size` in
//!    `param_schema` so `Strategy::perturbation_params` automatically tests `+/-15%` risk-parameter
//!    neighbors inside 8-block symmetric CSCV PBO and the perturbation stability kill gate.

use crate::falsification::strategies::{
    FrictionConfig, KillCriteriaConfig, Strategy, StrategyScope, StrategySpecMeta,
};
use crate::indicators::atr_bands::compute_wilder_atr;
use crate::indicators::{
    param_f64, IndicatorInstanceRequest, IndicatorRegistry, ParamSchema, ParamType,
};
use crate::vault::{OhlcvBar, VaultPanel};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Named indicator binding inside a `DslStrategySpec`, mapping a local `alias` to a specific output trace of an `IndicatorRegistry` entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DslIndicatorDef {
    /// Unique local handle referenced by `DslOperand::Indicator` inside entry/exit conditions (e.g. `"ema_fast"`).
    pub alias: String,
    /// Registered indicator ID in `IndicatorRegistry` (e.g. `"rsi"`, `"talib_bbands"`, `"bab_vol_term_structure"`).
    pub indicator_id: String,
    /// JSON parameter overrides forwarded to `Indicator::compute`.
    #[serde(default)]
    pub params: Value,
    /// 0-based index into `IndicatorOutput::series` (falls back to `0` if out of range; e.g. `0` = Upper, `1` = Mid for `talib_bbands`).
    #[serde(default)]
    pub series_index: usize,
}

/// Left-hand or right-hand value source inside a `DslCondition`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DslOperand {
    /// Raw bar OHLCV field (`"open"`, `"high"`, `"low"`, `"close"`, or `"volume"`).
    Price { field: String }, // "open" | "high" | "low" | "close" | "volume"
    /// Computed trace of a `DslIndicatorDef` identified by its `alias`.
    Indicator { alias: String },
    /// Fixed finite scalar threshold (e.g. `50.0` or `0.35`).
    Constant { value: f64 },
}

/// Binary relational or causal crossover operator comparing two `DslOperand` values at bar `t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DslComparator {
    /// Strictly greater than at bar `t` (`left[t] > right[t]`).
    Gt,
    /// Greater than or equal at bar `t` (`left[t] >= right[t]`).
    Gte,
    /// Strictly less than at bar `t` (`left[t] < right[t]`).
    Lt,
    /// Less than or equal at bar `t` (`left[t] <= right[t]`).
    Lte,
    /// Causal upward crossover (`left[t - 1] <= right[t - 1]` and `left[t] > right[t]`).
    CrossesAbove,
    /// Causal downward crossover (`left[t - 1] >= right[t - 1]` and `left[t] < right[t]`).
    CrossesBelow,
}

/// Atomic boolean predicate (`left op right`) evaluated causally at bar `t`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DslCondition {
    /// Left-hand operand evaluated at `t` (and `t - 1` for crossover operators).
    pub left: DslOperand,
    /// Comparison or crossover operator.
    pub op: DslComparator,
    /// Right-hand operand evaluated at `t` (and `t - 1` for crossover operators).
    pub right: DslOperand,
}

/// Complete serializable JSON specification for a user- or agent-authored causal rule-based strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DslStrategySpec {
    /// Stable strategy identifier (normalized to `custom_*` by `sanitize_dsl_id`).
    pub id: String,
    /// Human-readable strategy title shown in the workbench and scorecard.
    pub name: String,
    /// Optional prose summary of the trading hypothesis.
    #[serde(default)]
    pub description: String,
    /// Whether `entry_short` rules are permitted to open negative (`-position_size`) positions.
    #[serde(default)]
    pub allow_short: bool,
    /// Target portfolio weight magnitude (`0.05..=1.0`) allocated while a signal is active.
    #[serde(default = "default_position_size")]
    pub position_size: f64,
    /// Wilder ATR lookback period used to scale trailing stops and take-profit targets.
    #[serde(default = "default_atr_period")]
    pub atr_period: usize,
    /// Trailing stop distance in Wilder ATR multiples (`0.0` disables the ATR stop).
    #[serde(default = "default_atr_stop_mult")]
    pub atr_stop_mult: f64,
    /// Fixed take-profit target distance from entry close in Wilder ATR multiples (`0.0` disables take-profit).
    #[serde(default)]
    pub atr_tp_mult: f64,
    /// Maximum bars a position may remain open before a forced time-stop exit (`0` disables the time stop).
    #[serde(default)]
    pub max_holding_bars: usize,
    /// Assumed one-way execution slippage in basis points (`1 bps = 0.01%`).
    #[serde(default = "default_slippage")]
    pub slippage_bps: f64,
    /// Assumed one-way brokerage/exchange commission in basis points.
    #[serde(default = "default_commission")]
    pub commission_bps: f64,
    /// Indicator instances precomputed and bound to local aliases before rule evaluation.
    #[serde(default)]
    pub indicators: Vec<DslIndicatorDef>,
    /// Conjunctive (`ALL` must hold) conditions required to enter a long position when flat.
    #[serde(default)]
    pub entry_long: Vec<DslCondition>,
    /// Disjunctive (`ANY` triggers exit) rule conditions closing an active long position.
    #[serde(default)]
    pub exit_long: Vec<DslCondition>,
    /// Conjunctive (`ALL` must hold) conditions required to enter a short position when flat and `allow_short == true`.
    #[serde(default)]
    pub entry_short: Vec<DslCondition>,
    /// Disjunctive (`ANY` triggers exit) rule conditions closing an active short position.
    #[serde(default)]
    pub exit_short: Vec<DslCondition>,
}

/// Default DSL position weight (`1.0` = 100% notional).
fn default_position_size() -> f64 {
    1.0
}
/// Default Wilder ATR lookback (`14` bars) for DSL trailing stops and take-profit targets.
fn default_atr_period() -> usize {
    14
}
/// Default trailing ATR stop distance (`2.5x` ATR).
fn default_atr_stop_mult() -> f64 {
    2.5
}
/// Default one-way slippage assumption (`3.0` bps).
fn default_slippage() -> f64 {
    3.0
}
/// Default one-way commission assumption (`1.0` bps).
fn default_commission() -> f64 {
    1.0
}

/// Normalize an arbitrary user-provided DSL ID into a `custom_`-prefixed lowercase alphanumeric/underscore slug.
pub fn sanitize_dsl_id(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('_').to_string();
    if trimmed.is_empty() {
        format!("custom_{}", chrono::Utc::now().timestamp_millis())
    } else if trimmed.starts_with("custom_") {
        trimmed
    } else {
        format!("custom_{trimmed}")
    }
}

/// Statically validate a `DslStrategySpec` against `indicators` before compilation or persistence.
pub fn validate_dsl_spec(spec: &DslStrategySpec, indicators: &IndicatorRegistry) -> Result<()> {
    if spec.name.trim().is_empty() {
        return Err(anyhow!("Strategy name cannot be empty"));
    }
    if spec.entry_long.is_empty() && (!spec.allow_short || spec.entry_short.is_empty()) {
        return Err(anyhow!(
            "Define at least one entry_long condition (or entry_short when allow_short is enabled)"
        ));
    }
    if !(0.05..=1.0).contains(&spec.position_size) {
        return Err(anyhow!("position_size must be between 0.05 and 1.0"));
    }
    if spec.slippage_bps + spec.commission_bps <= 0.0 {
        return Err(anyhow!(
            "slippage_bps + commission_bps must be > 0 (zero-cost sims disallowed)"
        ));
    }

    let known_ids: HashSet<String> = indicators.catalog().into_iter().map(|c| c.id).collect();
    let mut aliases = HashSet::new();
    for ind in &spec.indicators {
        let alias = ind.alias.trim();
        if alias.is_empty() {
            return Err(anyhow!("Indicator alias cannot be empty"));
        }
        if !aliases.insert(alias.to_string()) {
            return Err(anyhow!("Duplicate indicator alias '{}'", alias));
        }
        if !known_ids.contains(&ind.indicator_id) {
            return Err(anyhow!(
                "Unknown indicator_id '{}' for alias '{}'",
                ind.indicator_id,
                alias
            ));
        }
    }

    let check_operand = |op: &DslOperand| -> Result<()> {
        match op {
            DslOperand::Price { field } => match field.as_str() {
                "open" | "high" | "low" | "close" | "volume" => Ok(()),
                other => Err(anyhow!("Invalid price field '{}'", other)),
            },
            DslOperand::Indicator { alias } => {
                if !aliases.contains(alias) {
                    return Err(anyhow!("Condition references unknown indicator alias '{}'", alias));
                }
                Ok(())
            }
            DslOperand::Constant { value } => {
                if !value.is_finite() {
                    return Err(anyhow!("Constant operand must be finite"));
                }
                Ok(())
            }
        }
    };

    for cond in spec
        .entry_long
        .iter()
        .chain(spec.exit_long.iter())
        .chain(spec.entry_short.iter())
        .chain(spec.exit_short.iter())
    {
        check_operand(&cond.left)?;
        check_operand(&cond.right)?;
    }

    Ok(())
}

/// Validated, executable `Strategy` wrapper around a `DslStrategySpec` and shared `IndicatorRegistry`.
pub struct DslCompiledStrategy {
    spec: DslStrategySpec,
    indicators: Arc<IndicatorRegistry>,
}

impl DslCompiledStrategy {
    /// Validate `spec` against `indicators` and construct an executable causal `DslCompiledStrategy`.
    pub fn new(spec: DslStrategySpec, indicators: Arc<IndicatorRegistry>) -> Result<Self> {
        validate_dsl_spec(&spec, &indicators)?;
        Ok(Self { spec, indicators })
    }

    /// Borrow the underlying validated `DslStrategySpec`.
    pub fn spec(&self) -> &DslStrategySpec {
        &self.spec
    }
}

/// Resolve a `DslOperand` at bar `idx`, returning `None` if an indicator is still warming up or a price is non-finite.
fn eval_operand(
    op: &DslOperand,
    bars: &[OhlcvBar],
    series_map: &HashMap<String, Vec<Option<f64>>>,
    idx: usize,
) -> Option<f64> {
    match op {
        DslOperand::Price { field } => {
            let b = bars.get(idx)?;
            let v = match field.as_str() {
                "open" => b.open,
                "high" => b.high,
                "low" => b.low,
                "close" => b.close,
                "volume" => b.volume,
                _ => return None,
            };
            if v.is_finite() {
                Some(v)
            } else {
                None
            }
        }
        DslOperand::Indicator { alias } => series_map.get(alias).and_then(|v| v.get(idx).copied()).flatten(),
        DslOperand::Constant { value } => Some(*value),
    }
}

/// Causally evaluate a single `DslCondition` at bar `t` (inspecting only `t` and, for crossovers, `t - 1`).
fn eval_condition(
    cond: &DslCondition,
    bars: &[OhlcvBar],
    series_map: &HashMap<String, Vec<Option<f64>>>,
    t: usize,
) -> bool {
    // Missing/warm-up values on either side evaluate to `false` so positions never trigger on uninitialized lookbacks.
    let (Some(l_cur), Some(r_cur)) = (
        eval_operand(&cond.left, bars, series_map, t),
        eval_operand(&cond.right, bars, series_map, t),
    ) else {
        return false;
    };

    match cond.op {
        DslComparator::Gt => l_cur > r_cur,
        DslComparator::Gte => l_cur >= r_cur,
        DslComparator::Lt => l_cur < r_cur,
        DslComparator::Lte => l_cur <= r_cur,
        DslComparator::CrossesAbove => {
            if t == 0 {
                return false;
            }
            let (Some(l_prev), Some(r_prev)) = (
                eval_operand(&cond.left, bars, series_map, t - 1),
                eval_operand(&cond.right, bars, series_map, t - 1),
            ) else {
                return false;
            };
            l_prev <= r_prev && l_cur > r_cur
        }
        DslComparator::CrossesBelow => {
            if t == 0 {
                return false;
            }
            let (Some(l_prev), Some(r_prev)) = (
                eval_operand(&cond.left, bars, series_map, t - 1),
                eval_operand(&cond.right, bars, series_map, t - 1),
            ) else {
                return false;
            };
            l_prev >= r_prev && l_cur < r_cur
        }
    }
}

impl Strategy for DslCompiledStrategy {
    fn meta(&self) -> StrategySpecMeta {
        StrategySpecMeta {
            id: self.spec.id.clone(),
            name: format!("{} [DSL]", self.spec.name),
            description: if self.spec.description.is_empty() {
                format!(
                    "Custom GUI/MCP DSL strategy with {} indicator(s), {} long entry rule(s).",
                    self.spec.indicators.len(),
                    self.spec.entry_long.len()
                )
            } else {
                self.spec.description.clone()
            },
            scope: StrategyScope::SingleSymbol,
            reference_blueprint: "Pyrite Custom Causal Rule DSL (JSON -> Pure Rust)".to_string(),
            recommended_vaults: vec![
                "multi_asset_etf_daily_20y_v1".to_string(),
                "crypto_perp_daily_6y_v1".to_string(),
                "g10_fx_daily_20y_v1".to_string(),
                "intraday_equities_5m".to_string(),
            ],
            allow_short: self.spec.allow_short,
            max_gross_leverage: self.spec.position_size.clamp(0.05, 1.0),
            max_position_weight: self.spec.position_size.clamp(0.05, 1.0),
            rebalance_cadence_bars: 1,
            feature_lookback_bars: 50,
            max_holding_bars: if self.spec.max_holding_bars > 0 {
                self.spec.max_holding_bars
            } else {
                25
            },
            default_friction: FrictionConfig {
                slippage_bps: self.spec.slippage_bps.max(0.5),
                commission_bps: self.spec.commission_bps.max(0.0),
                spread_mult: 1.0,
                delay_bars: 0,
            },
            kill_criteria: KillCriteriaConfig::default(),
            // Expose runtime risk multipliers so CSCV PBO perturbation tests neighborhood stability!
            param_schema: vec![
                ParamSchema {
                    key: "atr_stop_mult".to_string(),
                    label: "ATR Stop Mult".to_string(),
                    description: "Trailing stop distance in ATR multiples (0 disables)".to_string(),
                    param_type: ParamType::Float {
                        min: 0.0,
                        max: 8.0,
                        step: 0.25,
                    },
                    default_value: json!(self.spec.atr_stop_mult),
                },
                ParamSchema {
                    key: "position_size".to_string(),
                    label: "Position Weight".to_string(),
                    description: "Fraction of equity allocated per active signal".to_string(),
                    param_type: ParamType::Float {
                        min: 0.1,
                        max: 1.0,
                        step: 0.05,
                    },
                    default_value: json!(self.spec.position_size),
                },
            ],
        }
    }

    fn generate_panel_weights(&self, panel: &VaultPanel, _params: &Value) -> Result<Vec<Vec<f64>>> {
        Ok(vec![vec![0.0; panel.symbols.len()]; panel.dates_sec.len()])
    }

    fn generate_symbol_weights(&self, bars: &[OhlcvBar], params: &Value) -> Result<Vec<f64>> {
        let n = bars.len();
        let mut weights = vec![0.0f64; n];
        if n < 5 {
            return Ok(weights);
        }

        let stop_mult = param_f64(params, "atr_stop_mult", self.spec.atr_stop_mult, 0.0, 12.0);
        let pos_size = param_f64(params, "position_size", self.spec.position_size, 0.05, 1.0);
        let tp_mult = self.spec.atr_tp_mult.max(0.0);
        let max_hold = self.spec.max_holding_bars;
        let atr_p = self.spec.atr_period.clamp(2, 100);

        // Compute every referenced indicator strictly causally via IndicatorRegistry
        let mut series_map: HashMap<String, Vec<Option<f64>>> =
            HashMap::with_capacity(self.spec.indicators.len());
        for ind in &self.spec.indicators {
            let req = IndicatorInstanceRequest {
                instance_id: format!("dsl_{}", ind.alias),
                indicator_id: ind.indicator_id.clone(),
                params: ind.params.clone(),
            };
            let out = self.indicators.compute_instance(bars, &req)?;
            let ser = out
                .series
                .get(ind.series_index)
                .or_else(|| out.series.first())
                .ok_or_else(|| {
                    anyhow!(
                        "Indicator '{}' (alias '{}') produced no series",
                        ind.indicator_id,
                        ind.alias
                    )
                })?;
            let vals: Vec<Option<f64>> = ser.points.iter().map(|p| p.value).collect();
            series_map.insert(ind.alias.clone(), vals);
        }

        let atr = compute_wilder_atr(bars, atr_p);

        let mut pos = 0.0f64;
        let mut stop_price = 0.0f64;
        let mut tp_price = 0.0f64;
        let mut bars_held = 0usize;

        for t in 1..n {
            let c = bars[t].close;
            let cur_atr = atr[t].unwrap_or(0.0);

            // 1. Manage active long/short positions first: ratchet trailing ATR stops only in the favorable
            // direction and exit if ANY (`OR`) stop, take-profit, time-stop, or rule exit condition fires.
            if pos > 0.0 {
                bars_held += 1;
                if stop_mult > 0.0 && cur_atr > 0.0 {
                    stop_price = stop_price.max(c - stop_mult * cur_atr);
                }
                let hit_stop = stop_mult > 0.0 && c < stop_price;
                let hit_tp = tp_mult > 0.0 && c >= tp_price;
                let hit_time = max_hold > 0 && bars_held >= max_hold;
                let hit_rule = !self.spec.exit_long.is_empty()
                    && self
                        .spec
                        .exit_long
                        .iter()
                        .any(|cond| eval_condition(cond, bars, &series_map, t));
                if hit_stop || hit_tp || hit_time || hit_rule {
                    pos = 0.0;
                    bars_held = 0;
                }
            } else if pos < 0.0 {
                bars_held += 1;
                if stop_mult > 0.0 && cur_atr > 0.0 {
                    stop_price = stop_price.min(c + stop_mult * cur_atr);
                }
                let hit_stop = stop_mult > 0.0 && c > stop_price;
                let hit_tp = tp_mult > 0.0 && c <= tp_price;
                let hit_time = max_hold > 0 && bars_held >= max_hold;
                let hit_rule = !self.spec.exit_short.is_empty()
                    && self
                        .spec
                        .exit_short
                        .iter()
                        .any(|cond| eval_condition(cond, bars, &series_map, t));
                if hit_stop || hit_tp || hit_time || hit_rule {
                    pos = 0.0;
                    bars_held = 0;
                }
            }

            // 2. When flat, require ALL (`AND`) entry conditions to hold simultaneously before opening a trade.
            if pos == 0.0 {
                let enter_long = !self.spec.entry_long.is_empty()
                    && self
                        .spec
                        .entry_long
                        .iter()
                        .all(|cond| eval_condition(cond, bars, &series_map, t));
                let enter_short = self.spec.allow_short
                    && !self.spec.entry_short.is_empty()
                    && self
                        .spec
                        .entry_short
                        .iter()
                        .all(|cond| eval_condition(cond, bars, &series_map, t));

                if enter_long {
                    pos = pos_size;
                    bars_held = 0;
                    stop_price = if stop_mult > 0.0 {
                        c - stop_mult * cur_atr
                    } else {
                        f64::NEG_INFINITY
                    };
                    tp_price = if tp_mult > 0.0 {
                        c + tp_mult * cur_atr
                    } else {
                        f64::INFINITY
                    };
                } else if enter_short {
                    pos = -pos_size;
                    bars_held = 0;
                    stop_price = if stop_mult > 0.0 {
                        c + stop_mult * cur_atr
                    } else {
                        f64::INFINITY
                    };
                    tp_price = if tp_mult > 0.0 {
                        c - tp_mult * cur_atr
                    } else {
                        f64::NEG_INFINITY
                    };
                }
            }

            weights[t] = pos;
        }

        Ok(weights)
    }
}

/// Starter DSL templates surfaced in the GUI Builder for 1-click experimentation.
pub fn preset_dsl_specs() -> Vec<DslStrategySpec> {
    vec![
        DslStrategySpec {
            id: "custom_ema_rsi_filter".to_string(),
            name: "EMA Crossover + RSI Filter".to_string(),
            description: "Enter long when fast EMA(12) crosses above slow EMA(26) while Wilder RSI(14) > 50; exit on cross-below or 2.5x ATR trailing stop.".to_string(),
            allow_short: false,
            position_size: 1.0,
            atr_period: 14,
            atr_stop_mult: 2.5,
            atr_tp_mult: 0.0,
            max_holding_bars: 0,
            slippage_bps: 3.0,
            commission_bps: 1.0,
            indicators: vec![
                DslIndicatorDef {
                    alias: "ema_fast".to_string(),
                    indicator_id: "talib_ema".to_string(),
                    params: json!({ "timeperiod": 12 }),
                    series_index: 0,
                },
                DslIndicatorDef {
                    alias: "ema_slow".to_string(),
                    indicator_id: "talib_ema".to_string(),
                    params: json!({ "timeperiod": 26 }),
                    series_index: 0,
                },
                DslIndicatorDef {
                    alias: "rsi14".to_string(),
                    indicator_id: "rsi".to_string(),
                    params: json!({ "period": 14 }),
                    series_index: 0,
                },
            ],
            entry_long: vec![
                DslCondition {
                    left: DslOperand::Indicator { alias: "ema_fast".to_string() },
                    op: DslComparator::CrossesAbove,
                    right: DslOperand::Indicator { alias: "ema_slow".to_string() },
                },
                DslCondition {
                    left: DslOperand::Indicator { alias: "rsi14".to_string() },
                    op: DslComparator::Gt,
                    right: DslOperand::Constant { value: 50.0 },
                },
            ],
            exit_long: vec![DslCondition {
                left: DslOperand::Indicator { alias: "ema_fast".to_string() },
                op: DslComparator::CrossesBelow,
                right: DslOperand::Indicator { alias: "ema_slow".to_string() },
            }],
            entry_short: Vec::new(),
            exit_short: Vec::new(),
        },
        DslStrategySpec {
            id: "custom_bbands_kaufman_trend".to_string(),
            name: "Bollinger Breakout + Kaufman ER Filter".to_string(),
            description: "Uses TA-Lib BBANDS(20) upper breakout gated by build-A-bot Kaufman Efficiency Ratio > 0.35 to filter chop.".to_string(),
            allow_short: false,
            position_size: 1.0,
            atr_period: 14,
            atr_stop_mult: 2.5,
            atr_tp_mult: 0.0,
            max_holding_bars: 40,
            slippage_bps: 3.0,
            commission_bps: 1.0,
            indicators: vec![
                DslIndicatorDef {
                    alias: "bb_upper".to_string(),
                    indicator_id: "talib_bbands".to_string(),
                    params: json!({ "timeperiod": 20, "nbdevup": 2.0, "nbdevdn": 2.0 }),
                    series_index: 0,
                },
                DslIndicatorDef {
                    alias: "bb_mid".to_string(),
                    indicator_id: "talib_bbands".to_string(),
                    params: json!({ "timeperiod": 20, "nbdevup": 2.0, "nbdevdn": 2.0 }),
                    series_index: 1,
                },
                DslIndicatorDef {
                    alias: "kaufman_er".to_string(),
                    indicator_id: "bab_vol_term_structure".to_string(),
                    params: json!({ "short_window": 5, "long_window": 20, "er_window": 10 }),
                    series_index: 1,
                },
            ],
            entry_long: vec![
                DslCondition {
                    left: DslOperand::Price { field: "close".to_string() },
                    op: DslComparator::CrossesAbove,
                    right: DslOperand::Indicator { alias: "bb_upper".to_string() },
                },
                DslCondition {
                    left: DslOperand::Indicator { alias: "kaufman_er".to_string() },
                    op: DslComparator::Gt,
                    right: DslOperand::Constant { value: 0.35 },
                },
            ],
            exit_long: vec![DslCondition {
                left: DslOperand::Price { field: "close".to_string() },
                op: DslComparator::Lt,
                right: DslOperand::Indicator { alias: "bb_mid".to_string() },
            }],
            entry_short: Vec::new(),
            exit_short: Vec::new(),
        },
        DslStrategySpec {
            id: "custom_rsi_vol_reversion".to_string(),
            name: "Calm-Vol RSI Reversion".to_string(),
            description: "Mean-reversion long when RSI(14) recovers above 32 while Volatility Regime ratio < 1.15; exit at RSI > 55 or 2x ATR stop.".to_string(),
            allow_short: false,
            position_size: 1.0,
            atr_period: 14,
            atr_stop_mult: 2.0,
            atr_tp_mult: 3.0,
            max_holding_bars: 20,
            slippage_bps: 3.0,
            commission_bps: 1.0,
            indicators: vec![
                DslIndicatorDef {
                    alias: "rsi14".to_string(),
                    indicator_id: "rsi".to_string(),
                    params: json!({ "period": 14 }),
                    series_index: 0,
                },
                DslIndicatorDef {
                    alias: "vol_ratio".to_string(),
                    indicator_id: "vol_regime".to_string(),
                    params: json!({ "short_window": 21, "long_window": 126 }),
                    series_index: 0,
                },
            ],
            entry_long: vec![
                DslCondition {
                    left: DslOperand::Indicator { alias: "rsi14".to_string() },
                    op: DslComparator::CrossesAbove,
                    right: DslOperand::Constant { value: 32.0 },
                },
                DslCondition {
                    left: DslOperand::Indicator { alias: "vol_ratio".to_string() },
                    op: DslComparator::Lt,
                    right: DslOperand::Constant { value: 1.15 },
                },
            ],
            exit_long: vec![DslCondition {
                left: DslOperand::Indicator { alias: "rsi14".to_string() },
                op: DslComparator::Gt,
                right: DslOperand::Constant { value: 55.0 },
            }],
            entry_short: Vec::new(),
            exit_short: Vec::new(),
        },
    ]
}
