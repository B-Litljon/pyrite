/**
 * Shared TypeScript data contracts for the Pyrite Strategy Falsification Workbench.
 *
 * Plain English:
 * Defines every data structure exchanged between the React UI and the Rust
 * backend—covering blinded market data vaults, technical indicators, chart
 * drawings, native & DSL strategies, statistical kill-gate scorecards,
 * severe-drop forensic reports, MCP server metadata, and live WebSocket replay.
 *
 * Mechanism & Rust JSON Serialization Note:
 * Every interface mirrors a `serde::Serialize` / `serde::Deserialize` struct or
 * tagged enum in the Rust workspace (`pyrite-core` and `pyrite-server`). Because
 * `serde_json` cannot represent IEEE-754 `f64::NAN` or `f64::INFINITY` in valid
 * JSON, Rust serializes non-finite `f64` values (or `Option<f64>::None`) as
 * `null`. Accordingly, fields that may be `NaN` during indicator warmup or
 * uncomputed during causality/canary checks—such as `IndicatorPoint.value`,
 * `KillGateCheck.observed`, `KillGateScorecard.causality_prefix_max_diff`, and
 * `CanaryAuditReport.max_abs_diff`—are typed as `number | null`.
 */

/**
 * Supported OHLCV bar aggregation intervals resampled on-the-fly by Polars in
 * the Rust backend (only timeframes >= a vault's `native_timeframe` are enabled).
 */
export type Timeframe = "5m" | "15m" | "1h" | "4h" | "1d" | "1w" | "1mo";

/**
 * Liveness and capability summary returned by `GET /api/health`.
 */
export interface HealthResponse {
  /** Operational status string (e.g. `"ok"`). */
  status: string;
  /** Backend application identifier (`"pyrite-server"`). */
  app: string;
  /** Semantic version of the running Rust binary. */
  version: string;
  /** Socket address the Axum HTTP server is bound to (loopback by default). */
  bind_addr: string;
  /** Number of blinded market data vaults discovered on disk. */
  vault_count: number;
  /** Cumulative count of audited Out-of-Sample unlock events recorded in SQLite/ledger. */
  oos_audit_entries: number;
  /** Whether any Python runtime is embedded (`false` in Pyrite's pure-Rust architecture). */
  python_runtime: boolean;
}

/**
 * Descriptor for an In-Sample blinded market data vault returned by `GET /api/vaults`.
 *
 * Mechanism:
 * `pyrite-core` enforces `is_cutoff` / `is_cutoff_sec` at the storage reader
 * boundary so OOS-1 and OOS-2 bars are never leaked to the browser or MCP tools.
 */
export interface VaultMetadata {
  /** Unique vault slug (e.g. `"us_equities_daily_15y_v1"`). */
  dataset_id: string;
  /** Underlying storage format or data family (e.g. Parquet vault). */
  source_kind: string;
  /** Total count of tradable symbols inside this vault. */
  n_symbols: number;
  /** Sorted ticker symbols available for charting and single-symbol runs. */
  symbols: string[];
  /** Optional mapping from symbol ticker to GICS/asset sector label for UI filtering. */
  symbol_sectors: Record<string, string>;
  /** ISO date (`YYYY-MM-DD`) of the earliest In-Sample bar. */
  is_start: string;
  /** Hard In-Sample ceiling date (`YYYY-MM-DD`); bars after this date are locked OOS. */
  is_cutoff: string;
  /** Hard In-Sample ceiling as a UTC Unix timestamp in seconds. */
  is_cutoff_sec: number;
  /** Total row count available within the In-Sample window across the vault. */
  is_rows: number;
  /** Count of distinct trading dates in the In-Sample partition. */
  is_unique_dates: number;
  /** Number of bars purged between train/test folds to prevent label overlap leakage. */
  purge_bars: number;
  /** Number of embargo bars dropped after a test fold to prevent serial-correlation leakage. */
  embargo_bars: number;
  /** Finest bar resolution stored natively in the vault's Parquet files. */
  native_timeframe: Timeframe;
  /** Valid target timeframes (>= `native_timeframe`) that Polars can resample into. */
  supported_timeframes: Timeframe[];
  /** Non-OHLCV feature columns present in the vault (e.g. insider/congressional flow fields). */
  extra_columns: string[];
}

/**
 * Single resampled OHLCV candlestick bar.
 */
export interface OhlcvBar {
  /** Bar open/timestamp in UTC Unix epoch seconds (cast to `UTCTimestamp` for `lightweight-charts`). */
  time: number;
  /** Human-readable ISO date or datetime string (`YYYY-MM-DD` or timestamp). */
  date_str: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

/**
 * Payload returned by `GET /api/bars` containing strictly In-Sample OHLCV bars.
 */
export interface BarQueryResult {
  vault_id: string;
  symbol: string;
  timeframe: Timeframe;
  /** Partition tier served (`"IS"` under normal blinded operation). */
  tier: string;
  /** Hard In-Sample cutoff date (`YYYY-MM-DD`) applied during loading. */
  is_cutoff: string;
  /** Hard In-Sample cutoff in UTC Unix seconds. */
  is_cutoff_sec: number;
  /** `true` when post-cutoff OOS rows existed on disk and were stripped by `pyrite-core`. */
  truncated_at_is_ceiling: boolean;
  /** Chronologically ordered In-Sample OHLCV bars. */
  bars: OhlcvBar[];
}

/**
 * Discriminated union describing the UI widget bounds for a tunable indicator
 * or strategy parameter serialized from Rust.
 */
export type ParamType =
  | { kind: "int"; min: number; max: number; step: number }
  | { kind: "float"; min: number; max: number; step: number }
  | { kind: "string"; placeholder: string }
  | { kind: "bool" };

/**
 * Schema entry for one configurable parameter on an indicator or native strategy.
 * Drives automatic slider/checkbox/text control generation in the right drawer.
 */
export interface ParamSchema {
  /** Parameter identifier key passed back in `params: Record<string, unknown>`. */
  key: string;
  /** Human-friendly display label in the UI. */
  label: string;
  /** Tooltip explanation of what the parameter controls. */
  description: string;
  /** Numeric range, boolean toggle, or string input specification. */
  param_type: ParamType;
  /** Default value used when an indicator or strategy is first selected. */
  default_value: unknown;
}

/**
 * Where an indicator renders in `ChartCanvas`:
 * - `"price_overlay"`: plotted directly over the main candlestick price scale.
 * - `"sub_pane"`: given its own time-synchronized horizontal chart pane below price.
 */
export type IndicatorPlacement = "price_overlay" | "sub_pane";

/**
 * Metadata for one technical indicator in the Rust / TA-Lib / Lab catalog
 * (`GET /api/indicators/catalog`).
 */
export interface IndicatorCatalogEntry {
  /** Unique backend identifier (e.g. `"ema_ribbon"`, `"rsi"`, `"talib_macd"`). */
  id: string;
  /** Display name shown in dropdowns and pane headers. */
  name: string;
  /** Grouping category (e.g. Overlap, Momentum, Volatility, Pattern Recognition, Lab). */
  category: string;
  /** Plain-English summary of the indicator's formula or signal meaning. */
  description: string;
  /** Target chart area (`"price_overlay"` or `"sub_pane"`). */
  placement: IndicatorPlacement;
  /** Tunable parameter definitions for this indicator. */
  param_schema: ParamSchema[];
}

/**
 * Client-side configuration for a stacked indicator instance active in the workspace
 * and persisted in SQLite layout state.
 */
export interface ActiveIndicatorConfig {
  /** Unique client instance key allowing multiple copies of the same indicator (e.g. two EMAs). */
  instance_id: string;
  /** Reference to `IndicatorCatalogEntry.id`. */
  indicator_id: string;
  /** Current user-adjusted parameter map keyed by `ParamSchema.key`. */
  params: Record<string, unknown>;
  /** Whether the instance is currently computed and rendered on the chart. */
  visible: boolean;
}

/**
 * Visual rendering style instructed by the Rust indicator engine for one output curve.
 */
export type SeriesStyle =
  | { kind: "line"; color: string; width: number; dashed: boolean }
  | { kind: "histogram"; up_color: string; down_color: string };

/**
 * Single time-aligned sample of an indicator output series.
 */
export interface IndicatorPoint {
  /** Bar timestamp in UTC Unix seconds. */
  time: number;
  /**
   * Computed indicator value, or `null` during lookback warmup bars where the
   * Rust engine produced `f64::NAN` (serialized to JSON `null` by `serde_json`).
   */
  value: number | null;
  /** Optional per-bar color override (used by directional histograms). */
  color?: string;
}

/**
 * One named curve or histogram inside a multi-output indicator (e.g. MACD line,
 * Signal line, and MACD Histogram).
 */
export interface IndicatorSeries {
  id: string;
  label: string;
  style: SeriesStyle;
  points: IndicatorPoint[];
}

/**
 * Computed time-series payload for one active indicator instance returned by
 * `POST /api/indicators/compute` or streamed via WebSocket replay frames.
 */
export interface IndicatorOutput {
  indicator_id: string;
  instance_id: string;
  /** Formatted title including active parameter values (e.g. `"RSI (14)"`). */
  title: string;
  placement: IndicatorPlacement;
  /** Horizontal guide levels to draw in sub-panes (e.g. `[30, 70]` for RSI or `[0]` for MACD). */
  reference_lines: number[];
  series: IndicatorSeries[];
}

/**
 * Interactive pointer and annotation tools selectable in `DrawingToolbar`.
 */
export type DrawingToolType =
  | "cursor"
  | "trendline"
  | "hline"
  | "rect"
  | "fib"
  | "ruler"
  | "note";

/**
 * Logical chart anchor coordinate stored in `(time, price)` space rather than
 * screen pixels so drawings stay locked to candles across pan, zoom, and resize.
 */
export interface DrawingPoint {
  /** Anchor timestamp in UTC Unix seconds. */
  time: number;
  /** Anchor price level on the main candlestick scale. */
  price: number;
}

/**
 * User- or MCP-created chart annotation persisted in SQLite (`drawings` table)
 * and scoped to `(vault_id, symbol, timeframe)`.
 */
export interface DrawingRecord {
  id: string;
  vault_id: string;
  symbol: string;
  timeframe: string;
  /** Geometry primitive to render in `ChartCanvas`'s SVG overlay (`"cursor"` is never stored). */
  tool_type: Exclude<DrawingToolType, "cursor">;
  /** 1 anchor point for `"hline"` / `"note"`, or 2 anchor points for lines/zones/fib/ruler. */
  points: DrawingPoint[];
  /** Stroke color, line thickness, and note text payload. */
  style: {
    color?: string;
    lineWidth?: number;
    text?: string;
  };
  created_at?: string;
  updated_at?: string;
}

/**
 * Catalog descriptor for a compiled pure-Rust falsification strategy returned by
 * `GET /api/strategies/catalog`.
 */
export interface StrategySpecMeta {
  id: string;
  name: string;
  description: string;
  /** Whether the strategy trades cross-sectionally across a vault or on a single symbol. */
  scope: "multi_asset_vault" | "single_symbol";
  /** Academic or internal `build-A-bot` reference blueprint citation. */
  reference_blueprint: string;
  /** Vault IDs for which this strategy's asset class assumptions were designed. */
  recommended_vaults: string[];
  allow_short: boolean;
  max_gross_leverage: number;
  max_position_weight: number;
  rebalance_cadence_bars: number;
  feature_lookback_bars: number;
  max_holding_bars: number;
  /** Default execution cost and 1+ bar execution delay assumptions. */
  default_friction: {
    slippage_bps: number;
    commission_bps: number;
    spread_mult: number;
    delay_bars: number;
  };
  /** Hard statistical thresholds required for the strategy to survive In-Sample falsification. */
  kill_criteria: {
    min_dsr: number;
    max_pbo: number;
    min_sharpe_after_2x_friction: number;
    max_drawdown: number;
    min_oos_trades: number;
    max_regime_concentration: number;
  };
  /** User-tunable strategy hyperparameters. */
  param_schema: ParamSchema[];
}

/**
 * Simple `(time, value)` sample used for equity, drawdown, and ML confidence curves.
 */
export interface TimeValuePoint {
  /** UTC Unix timestamp in seconds. */
  time: number;
  /** Scalar metric value at `time` (e.g. cumulative equity, drawdown %, or model probability). */
  value: number;
}

/**
 * Execution marker plotted directly above or below a candlestick on the main chart
 * to visualize strategy entries, exits, and position flips.
 */
export interface TradeMarker {
  time: number;
  position: "belowBar" | "aboveBar";
  color: string;
  shape: "arrowUp" | "arrowDown" | "circle";
  text: string;
  /** Trade direction label (e.g. `"LONG"`, `"SHORT"`, `"FLAT"`). */
  side: string;
  /** Target portfolio weight after execution. */
  weight: number;
}

/**
 * Audit outcome for a single statistical or economic kill gate inside a `KillGateScorecard`.
 */
export interface KillGateCheck {
  gate_id: string;
  label: string;
  /**
   * Measured metric value compared against `threshold`, or `null` when the Rust
   * metric evaluated to `f64::NAN` / `None` (for example, zero trades or skipped causality probe).
   */
  observed: number | null;
  threshold: number;
  /** Comparison operator string (e.g. `">="`, `"<="`). */
  comparator: string;
  /** `true` if `observed` satisfied `comparator threshold`; `false` triggers a `KILL` badge. */
  passed: boolean;
  /** Formatted diagnostic explanation showing observed vs. threshold numbers. */
  detail: string;
}

/**
 * Comprehensive statistical falsification scorecard computed in Rust (`pyrite-core`)
 * across full In-Sample returns, 2x friction stress, parameter perturbations,
 * CSCV Probability of Backtest Overfitting (PBO), and Deflated Sharpe Ratio (DSR).
 */
export interface KillGateScorecard {
  /** Overall verdict string—`"SURVIVED_IS_GATES"` only when every kill gate passes. */
  verdict: string;
  passed_gates: number;
  total_gates: number;
  /** Number of return observations evaluated. */
  n_obs: number;
  /** Annualization factor inferred from the timeframe (e.g. `252` for daily equities). */
  periods_per_year: number;
  /** Non-annualized per-bar Sharpe ratio. */
  sr_per_obs: number;
  /** Annualized baseline Sharpe ratio (after 1x friction). */
  sr_annualized: number;
  /** Sample skewness of strategy returns (penalizes negative-skew tail risk in DSR). */
  skew: number;
  /** Sample kurtosis of strategy returns (penalizes fat tails in Bailey-Lopez de Prado DSR). */
  kurt: number;
  /** Cumulative compounded return over the evaluated In-Sample span (decimal, e.g. `0.42` = +42%). */
  total_return: number;
  /** Maximum peak-to-trough equity drawdown fraction (positive decimal, e.g. `0.18` = -18% DD). */
  max_drawdown: number;
  /** Total executed trade count over the backtest. */
  trade_count: number;
  /** Mean per-bar portfolio turnover. */
  mean_turnover: number;
  /** Highest share of positive PnL concentrated in any single chronological regime block (0..1). */
  max_regime_concentration: number;
  /** Annualized Sharpe ratio when slippage and commissions are doubled (2x friction stress test). */
  min_2x_friction_sharpe_ann: number;
  /** Median annualized Sharpe across neighboring hyperparameter perturbations ( fragility check). */
  median_perturbation_sharpe_ann: number;
  /** Deflated Sharpe Ratio probability (`0..1`) accounting for non-normality and `dsr_n_trials`. */
  dsr: number;
  /** Cumulative vault trial count `N` logged in SQLite and applied as the multiple-testing penalty. */
  dsr_n_trials: number;
  /** Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting (`0..1`). */
  pbo: number;
  /** Harvey-Liu-Zhu multiple-testing haircut Sharpe ratio. */
  hlz_haircut_sr: number;
  /**
   * Maximum absolute signal difference between truncated prefix runs and the full-sample run.
   * Typed as `number | null` because Rust `f64::NAN` / `Option::None` serializes as JSON `null`
   * when prefix causality verification does not apply (e.g. static legacy artifacts).
   */
  causality_prefix_max_diff: number | null;
  /** Ordered list of individual kill-gate checks making up `verdict`. */
  gates: KillGateCheck[];
}

/**
 * Metrics and timestamps for one causal walk-forward out-of-train test fold.
 * Shaded onto the main candlestick canvas as green (pass) or red (fail) vertical bands.
 */
export interface WalkForwardFold {
  fold_index: number;
  train_start_sec: number;
  train_end_sec: number;
  test_start_sec: number;
  test_end_sec: number;
  test_start_date: string;
  test_end_date: string;
  n_test_bars: number;
  test_sharpe_ann: number;
  test_return: number;
  test_max_drawdown: number;
  passed: boolean;
}

/**
 * Performance slice for one of the 4 chronological In-Sample regime sub-blocks,
 * used to detect strategies whose apparent edge comes from a single macro era.
 */
export interface RegimeBlock {
  block_index: number;
  start_date: string;
  end_date: string;
  n_bars: number;
  total_return: number;
  sharpe_ann: number;
  max_drawdown: number;
  /** Fraction of total positive strategy gains generated inside this regime block (`0..1`). */
  positive_share: number;
}

/**
 * Single feature attribution (e.g. SHAP value or linear contribution) attached to
 * an external ML model's worst drawdown bar.
 */
export interface FeatureDriver {
  feature: string;
  contribution: number;
}

/**
 * Timestamp marker indicating where an external walk-forward ML model retrained weights,
 * rendered as a vertical cyan dashed line (`ML-F*`) on the main chart SVG overlay.
 */
export interface FoldRetrainMarker {
  time: number;
  date_str: string;
  fold_id: number;
}

/**
 * Result of a single prefix-truncation canary probe testing that signals at `t <= cutoff`
 * are invariant when future bars (`t > cutoff`) are mutated or removed.
 */
export interface CanaryProbeResult {
  probe_name: string;
  cutoff_date: string;
  cutoff_sec: number;
  bars_compared: number;
  /**
   * Worst absolute signal discrepancy across `bars_compared`.
   * `number | null` because Rust `f64::NAN` serializes to JSON `null` if `bars_compared === 0`.
   */
  max_abs_diff: number | null;
  passed: boolean;
}

/**
 * Aggregate zero-lookahead canary audit attached to native and external strategy runs.
 */
export interface CanaryAuditReport {
  /** Summary status tag (e.g. `"VERIFIED"`, `"FAILED"`, `"UNVERIFIED_EXTERNAL"`). */
  status: string;
  runner_id: string | null;
  /** Maximum permitted floating-point discrepancy (e.g. `1e-12`). */
  tolerance: number;
  /**
   * Worst `max_abs_diff` observed across all `probes`.
   * `number | null` because Rust `f64::NAN` / `Option::None` serializes to JSON `null`
   * when no live callable runner was available to probe.
   */
  max_abs_diff: number | null;
  passed: boolean;
  elapsed_ms: number;
  probes: CanaryProbeResult[];
  detail: string;
}

/**
 * Pre-registered research hypothesis record stored in SQLite (`hypotheses` table)
 * to cap trial count per economic thesis and prevent undisciplined parameter mining.
 */
export interface HypothesisRecord {
  hypothesis_id: string;
  title: string;
  /** Pre-registered economic mechanism explaining why the edge should exist. */
  thesis: string;
  vault_id: string;
  symbol: string;
  timeframe: string;
  target_metric: string;
  /** Maximum number of falsification runs allowed under this hypothesis before `EXHAUSTED`. */
  trial_budget: number;
  /** Number of runs executed against this hypothesis so far. */
  trials_used: number;
  status: "OPEN" | "EXHAUSTED" | "FALSIFIED" | "ARCHIVED";
  created_at: string;
  updated_at: string;
}

/**
 * Major peak-to-trough drawdown episode extracted from a strategy's equity curve
 * and surfaced in `DropInvestigator` for macro/news root-cause analysis.
 */
export interface DrawdownEvent {
  event_id: string;
  peak_time: number;
  peak_date: string;
  trough_time: number;
  trough_date: string;
  /** ISO date when equity reclaimed the prior peak, or `null` if still underwater at IS cutoff. */
  recovery_date: string | null;
  /** Peak-to-trough decline percentage (e.g. `14.5` for a -14.5% drop). */
  drawdown_pct: number;
  duration_bars: number;
  /** UTC Unix timestamp of the single largest losing bar within this drawdown window. */
  worst_bar_time: number;
  worst_bar_date: string;
  worst_bar_return_pct: number;
  worst_bar_price: number | null;
  /** Optional external ML predicted probability on `worst_bar_date`. */
  worst_bar_prob?: number | null;
  /** Optional external ML confidence score on `worst_bar_date`. */
  worst_bar_confidence?: number | null;
  /** Optional top SHAP / feature attribution drivers explaining the model's position on `worst_bar_date`. */
  worst_bar_drivers?: FeatureDriver[];
}

/**
 * Named indicator binding inside a custom DSL strategy (`StrategyBuilder`),
 * referencing any indicator in the Rust / TA-Lib catalog and selecting one output curve.
 */
export interface DslIndicatorDef {
  /** Short identifier (e.g. `"ema_fast"`) referenced by `DslOperand` conditions. */
  alias: string;
  /** Catalog ID of the indicator to compute in Rust. */
  indicator_id: string;
  /** Parameter map passed to the indicator engine. */
  params: Record<string, unknown>;
  /** Zero-based index into `IndicatorOutput.series` (e.g. `0` = MACD line, `1` = Signal, `2` = Hist). */
  series_index: number;
}

/**
 * Left- or right-hand side value of a boolean `DslCondition`: either a raw OHLCV bar
 * field, a bound `DslIndicatorDef` alias, or a fixed numeric threshold.
 */
export type DslOperand =
  | { kind: "price"; field: "open" | "high" | "low" | "close" | "volume" }
  | { kind: "indicator"; alias: string }
  | { kind: "constant"; value: number };

/**
 * Relational or crossover comparison operators evaluated causally bar-by-bar in Rust.
 */
export type DslComparator =
  | "gt"
  | "gte"
  | "lt"
  | "lte"
  | "crosses_above"
  | "crosses_below";

/**
 * Single boolean predicate (`left op right`) inside a DSL entry or exit rule list.
 */
export interface DslCondition {
  left: DslOperand;
  op: DslComparator;
  right: DslOperand;
}

/**
 * Complete zero-recompile custom strategy specification interpreted directly by
 * Pyrite's Rust DSL backtest engine (`POST /api/custom-strategies/run`).
 *
 * Semantics:
 * Entry rule lists use logical AND (`ALL` conditions must match on bar `t`, executing
 * causally on bar `t + 1`), while exit rule lists use logical OR (`ANY` rule or ATR
 * stop/take-profit/max-hold triggers exit).
 */
export interface DslStrategySpec {
  id: string;
  name: string;
  description: string;
  allow_short: boolean;
  /** Target capital allocation fraction (`0.1 .. 1.0`). */
  position_size: number;
  atr_period: number;
  /** Protective stop-loss distance in multiples of ATR (`0` disables ATR stop). */
  atr_stop_mult: number;
  /** Take-profit distance in multiples of ATR (`0` disables ATR take-profit). */
  atr_tp_mult: number;
  /** Time-stop in bars (`0` disables max-holding-period exit). */
  max_holding_bars: number;
  slippage_bps: number;
  commission_bps: number;
  indicators: DslIndicatorDef[];
  entry_long: DslCondition[];
  exit_long: DslCondition[];
  entry_short: DslCondition[];
  exit_short: DslCondition[];
}

/**
 * Persisted wrapper around a `DslStrategySpec` stored in SQLite (`custom_strategies` table).
 */
export interface CustomStrategyRecord {
  id: string;
  name: string;
  description: string;
  spec: DslStrategySpec;
  created_at: string;
  updated_at: string;
}

/**
 * Dated external RSS news article matched around a severe drawdown date.
 */
export interface NewsHeadline {
  title: string;
  source: string;
  published: string;
  link: string;
}

/**
 * Offline curated historical macro or regime shock event overlapping an investigated date.
 */
export interface MacroEventMatch {
  date: string;
  title: string;
  category: string;
  summary: string;
}

/**
 * Neighboring OHLCV bar around an investigated shock date for local price-action context.
 */
export interface DropContextBar {
  date: string;
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  return_pct: number;
}

/**
 * Forensic report returned by `POST /api/investigate/drop` combining local bar
 * technicals, curated macro shock catalog hits, and dated news headlines—strictly
 * clamped to dates `<= is_cutoff` so OOS events can never be queried.
 */
export interface DropInvestigationReport {
  vault_id: string;
  symbol: string;
  timeframe: string;
  is_cutoff: string;
  target_date: string;
  target_time: number;
  target_price: number;
  bar_return_pct: number;
  /** 14-bar RSI on `target_date` (`null` if within warmup window / Rust `f64::NAN`). */
  rsi_14: number | null;
  /** 14-bar Normalized ATR % on `target_date` (`null` if within warmup window / Rust `f64::NAN`). */
  natr_14: number | null;
  /** Volume relative to 20-bar trailing mean (`null` if within warmup window / Rust `f64::NAN`). */
  vol_rel: number | null;
  surrounding_bars: DropContextBar[];
  macro_events: MacroEventMatch[];
  news_headlines: NewsHeadline[];
  /** Diagnostic string indicating RSS fetch status or offline cache fallback. */
  news_status: string;
  /** Pre-formatted summary string ready to be pinned onto the target candle as a chart note. */
  suggested_note: string;
  /** Drawing ID if `auto_pin_note` was requested on the backend, otherwise `null`. */
  pinned_drawing_id: string | null;
}

/**
 * Connection and tool discovery metadata for Pyrite's built-in Rust MCP server
 * (`GET /api/mcp/info`), displayed in the `MCP` sub-tab of `FalsificationPanel`.
 */
export interface McpInfo {
  name: string;
  protocol_version: string;
  /** Streamable HTTP JSON-RPC endpoint URL (e.g. `http://127.0.0.1:.../mcp`). */
  http_endpoint: string;
  /** Binary path or command for stdio MCP transport (`--mcp-stdio`). */
  stdio_command: string;
  /** Command-line arguments required to launch Pyrite in stdio MCP mode. */
  stdio_args: string[];
  tool_count: number;
  /** Names of all MCP tools exposed to LLM agents (vault readers, DSL runner, external ML submitter, etc.). */
  tools: string[];
}

/**
 * Normalized frontend view model representing any completed falsification run—whether
 * produced by a native Rust strategy, the visual DSL `StrategyBuilder`, a read-only
 * legacy `build-A-bot` artifact, or an external ML model submitted via MCP.
 *
 * Drives both the scorecard tables in `FalsificationPanel` and the synchronized
 * equity, drawdown, trade marker, walk-forward band, and ML confidence overlays in `ChartCanvas`.
 */
export interface FalsificationResultView {
  id: string;
  title: string;
  source: "native_strategy" | "legacy_artifact" | "dsl_strategy" | "external_model";
  vault_id: string;
  symbol: string;
  is_cutoff: string;
  scorecard: KillGateScorecard;
  walk_forward_folds: WalkForwardFold[];
  regime_blocks: RegimeBlock[];
  equity_curve: TimeValuePoint[];
  drawdown_curve: TimeValuePoint[];
  trade_markers: TradeMarker[];
  drawdown_events: DrawdownEvent[];
  hypothesis_id?: string | null;
  canary_audit?: CanaryAuditReport | null;
  /** Optional timestamps where an external walk-forward ML model retrained across folds. */
  ml_fold_boundaries?: FoldRetrainMarker[];
  /** Optional bar-by-bar model probability / confidence series plotted in `MlConfidencePane`. */
  ml_confidence_curve?: TimeValuePoint[];
}

/**
 * Compact metadata row for a cached SQLite experiment run (`GET /api/falsification/runs`),
 * allowing one-click reload of past native, DSL, or MCP-submitted external ML runs.
 */
export interface StrategyRunSummary {
  run_id: string;
  vault_id: string;
  symbol: string;
  timeframe: string;
  strategy_id: string;
  verdict: string;
  sharpe_ann: number;
  dsr: number;
  pbo: number;
  max_drawdown: number;
  params_json: string;
  created_at: string;
}

/**
 * Entry in the read-only legacy artifact catalog (`GET /api/artifacts`), pointing
 * to historical `build-A-bot` trial ledgers, Parquet trade logs, or experiment JSONs.
 */
export interface ArtifactCatalogEntry {
  id: string;
  name: string;
  source_kind: string;
  vault_id: string;
  symbol: string;
  detail: string;
  source_path: string;
}

/**
 * Tagged union of server-to-client WebSocket messages emitted by `/api/ws/replay`.
 *
 * Mechanism:
 * Guarantees zero lookahead at the transport layer: the Rust server holds the
 * full In-Sample series in memory and transmits only bars `0..=cursor` in `"snapshot"`,
 * followed by single incremental `"bar_tick"` frames as the replay clock advances.
 */
export type ReplayServerMsg =
  | {
      type: "snapshot";
      vault_id: string;
      symbol: string;
      timeframe: string;
      is_cutoff: string;
      cursor: number;
      total_bars: number;
      playing: boolean;
      speed: number;
      bars: OhlcvBar[];
      indicators: IndicatorOutput[];
    }
  | {
      type: "bar_tick";
      cursor: number;
      total_bars: number;
      playing: boolean;
      speed: number;
      bar: OhlcvBar;
      indicators: IndicatorOutput[];
    }
  | {
      type: "status";
      cursor: number;
      total_bars: number;
      playing: boolean;
      speed: number;
    }
  | {
      type: "error";
      message: string;
    };
