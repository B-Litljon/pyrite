export type Timeframe = "5m" | "15m" | "1h" | "4h" | "1d" | "1w" | "1mo";

export interface HealthResponse {
  status: string;
  app: string;
  version: string;
  bind_addr: string;
  vault_count: number;
  oos_audit_entries: number;
  python_runtime: boolean;
}

export interface VaultMetadata {
  dataset_id: string;
  source_kind: string;
  n_symbols: number;
  symbols: string[];
  symbol_sectors: Record<string, string>;
  is_start: string;
  is_cutoff: string;
  is_cutoff_sec: number;
  is_rows: number;
  is_unique_dates: number;
  purge_bars: number;
  embargo_bars: number;
  native_timeframe: Timeframe;
  supported_timeframes: Timeframe[];
  extra_columns: string[];
}

export interface OhlcvBar {
  time: number;
  date_str: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface BarQueryResult {
  vault_id: string;
  symbol: string;
  timeframe: Timeframe;
  tier: string;
  is_cutoff: string;
  is_cutoff_sec: number;
  truncated_at_is_ceiling: boolean;
  bars: OhlcvBar[];
}

export type ParamType =
  | { kind: "int"; min: number; max: number; step: number }
  | { kind: "float"; min: number; max: number; step: number }
  | { kind: "string"; placeholder: string }
  | { kind: "bool" };

export interface ParamSchema {
  key: string;
  label: string;
  description: string;
  param_type: ParamType;
  default_value: unknown;
}

export type IndicatorPlacement = "price_overlay" | "sub_pane";

export interface IndicatorCatalogEntry {
  id: string;
  name: string;
  category: string;
  description: string;
  placement: IndicatorPlacement;
  param_schema: ParamSchema[];
}

export interface ActiveIndicatorConfig {
  instance_id: string;
  indicator_id: string;
  params: Record<string, unknown>;
  visible: boolean;
}

export type SeriesStyle =
  | { kind: "line"; color: string; width: number; dashed: boolean }
  | { kind: "histogram"; up_color: string; down_color: string };

export interface IndicatorPoint {
  time: number;
  value: number | null;
  color?: string;
}

export interface IndicatorSeries {
  id: string;
  label: string;
  style: SeriesStyle;
  points: IndicatorPoint[];
}

export interface IndicatorOutput {
  indicator_id: string;
  instance_id: string;
  title: string;
  placement: IndicatorPlacement;
  reference_lines: number[];
  series: IndicatorSeries[];
}

export type DrawingToolType =
  | "cursor"
  | "trendline"
  | "hline"
  | "rect"
  | "fib"
  | "ruler"
  | "note";

export interface DrawingPoint {
  time: number;
  price: number;
}

export interface DrawingRecord {
  id: string;
  vault_id: string;
  symbol: string;
  timeframe: string;
  tool_type: Exclude<DrawingToolType, "cursor">;
  points: DrawingPoint[];
  style: {
    color?: string;
    lineWidth?: number;
    text?: string;
  };
  created_at?: string;
  updated_at?: string;
}

export interface StrategySpecMeta {
  id: string;
  name: string;
  description: string;
  scope: "multi_asset_vault" | "single_symbol";
  reference_blueprint: string;
  recommended_vaults: string[];
  allow_short: boolean;
  max_gross_leverage: number;
  max_position_weight: number;
  rebalance_cadence_bars: number;
  feature_lookback_bars: number;
  max_holding_bars: number;
  default_friction: {
    slippage_bps: number;
    commission_bps: number;
    spread_mult: number;
    delay_bars: number;
  };
  kill_criteria: {
    min_dsr: number;
    max_pbo: number;
    min_sharpe_after_2x_friction: number;
    max_drawdown: number;
    min_oos_trades: number;
    max_regime_concentration: number;
  };
  param_schema: ParamSchema[];
}

export interface TimeValuePoint {
  time: number;
  value: number;
}

export interface TradeMarker {
  time: number;
  position: "belowBar" | "aboveBar";
  color: string;
  shape: "arrowUp" | "arrowDown" | "circle";
  text: string;
  side: string;
  weight: number;
}

export interface KillGateCheck {
  gate_id: string;
  label: string;
  observed: number | null;
  threshold: number;
  comparator: string;
  passed: boolean;
  detail: string;
}

export interface KillGateScorecard {
  verdict: string;
  passed_gates: number;
  total_gates: number;
  n_obs: number;
  periods_per_year: number;
  sr_per_obs: number;
  sr_annualized: number;
  skew: number;
  kurt: number;
  total_return: number;
  max_drawdown: number;
  trade_count: number;
  mean_turnover: number;
  max_regime_concentration: number;
  min_2x_friction_sharpe_ann: number;
  median_perturbation_sharpe_ann: number;
  dsr: number;
  dsr_n_trials: number;
  pbo: number;
  hlz_haircut_sr: number;
  causality_prefix_max_diff: number | null;
  gates: KillGateCheck[];
}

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

export interface RegimeBlock {
  block_index: number;
  start_date: string;
  end_date: string;
  n_bars: number;
  total_return: number;
  sharpe_ann: number;
  max_drawdown: number;
  positive_share: number;
}

export interface FeatureDriver {
  feature: string;
  contribution: number;
}

export interface FoldRetrainMarker {
  time: number;
  date_str: string;
  fold_id: number;
}

export interface CanaryProbeResult {
  probe_name: string;
  cutoff_date: string;
  cutoff_sec: number;
  bars_compared: number;
  max_abs_diff: number | null;
  passed: boolean;
}

export interface CanaryAuditReport {
  status: string;
  runner_id: string | null;
  tolerance: number;
  max_abs_diff: number | null;
  passed: boolean;
  elapsed_ms: number;
  probes: CanaryProbeResult[];
  detail: string;
}

export interface HypothesisRecord {
  hypothesis_id: string;
  title: string;
  thesis: string;
  vault_id: string;
  symbol: string;
  timeframe: string;
  target_metric: string;
  trial_budget: number;
  trials_used: number;
  status: "OPEN" | "EXHAUSTED" | "FALSIFIED" | "ARCHIVED";
  created_at: string;
  updated_at: string;
}

export interface DrawdownEvent {
  event_id: string;
  peak_time: number;
  peak_date: string;
  trough_time: number;
  trough_date: string;
  recovery_date: string | null;
  drawdown_pct: number;
  duration_bars: number;
  worst_bar_time: number;
  worst_bar_date: string;
  worst_bar_return_pct: number;
  worst_bar_price: number | null;
  worst_bar_prob?: number | null;
  worst_bar_confidence?: number | null;
  worst_bar_drivers?: FeatureDriver[];
}

export interface DslIndicatorDef {
  alias: string;
  indicator_id: string;
  params: Record<string, unknown>;
  series_index: number;
}

export type DslOperand =
  | { kind: "price"; field: "open" | "high" | "low" | "close" | "volume" }
  | { kind: "indicator"; alias: string }
  | { kind: "constant"; value: number };

export type DslComparator =
  | "gt"
  | "gte"
  | "lt"
  | "lte"
  | "crosses_above"
  | "crosses_below";

export interface DslCondition {
  left: DslOperand;
  op: DslComparator;
  right: DslOperand;
}

export interface DslStrategySpec {
  id: string;
  name: string;
  description: string;
  allow_short: boolean;
  position_size: number;
  atr_period: number;
  atr_stop_mult: number;
  atr_tp_mult: number;
  max_holding_bars: number;
  slippage_bps: number;
  commission_bps: number;
  indicators: DslIndicatorDef[];
  entry_long: DslCondition[];
  exit_long: DslCondition[];
  entry_short: DslCondition[];
  exit_short: DslCondition[];
}

export interface CustomStrategyRecord {
  id: string;
  name: string;
  description: string;
  spec: DslStrategySpec;
  created_at: string;
  updated_at: string;
}

export interface NewsHeadline {
  title: string;
  source: string;
  published: string;
  link: string;
}

export interface MacroEventMatch {
  date: string;
  title: string;
  category: string;
  summary: string;
}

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

export interface DropInvestigationReport {
  vault_id: string;
  symbol: string;
  timeframe: string;
  is_cutoff: string;
  target_date: string;
  target_time: number;
  target_price: number;
  bar_return_pct: number;
  rsi_14: number | null;
  natr_14: number | null;
  vol_rel: number | null;
  surrounding_bars: DropContextBar[];
  macro_events: MacroEventMatch[];
  news_headlines: NewsHeadline[];
  news_status: string;
  suggested_note: string;
  pinned_drawing_id: string | null;
}

export interface McpInfo {
  name: string;
  protocol_version: string;
  http_endpoint: string;
  stdio_command: string;
  stdio_args: string[];
  tool_count: number;
  tools: string[];
}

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
  ml_fold_boundaries?: FoldRetrainMarker[];
  ml_confidence_curve?: TimeValuePoint[];
}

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

export interface ArtifactCatalogEntry {
  id: string;
  name: string;
  source_kind: string;
  vault_id: string;
  symbol: string;
  detail: string;
  source_path: string;
}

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
