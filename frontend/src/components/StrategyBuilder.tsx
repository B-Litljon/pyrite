/**
 * Visual zero-recompile causal DSL strategy builder (`Builder` sub-tab).
 *
 * Plain English:
 * Allows researchers to assemble custom indicator-and-price trading strategies
 * directly in the UI—picking any indicator from the Rust/TA-Lib/Lab catalog,
 * assigning it a short alias (like `ema_fast`), composing entry/exit boolean
 * crossover or threshold rules, setting ATR stop-loss/take-profit multipliers
 * and slippage, saving to SQLite, and running full walk-forward kill-gate audits
 * without writing or recompiling Rust code.
 *
 * Mechanism:
 * Edits an in-memory `DslStrategySpec` AST initialized from a built-in preset
 * (via `structuredClone` to isolate edits) or `emptySpec()`. Clicking `Save`
 * persists the spec via `POST /api/custom-strategies`; clicking `Save & Run`
 * posts the AST to `POST /api/custom-strategies/run`, where the Rust causal DSL
 * evaluator computes each bound indicator's `[series_index]` output curve,
 * requires `ALL` (`&&`) entry rules on bar `t` for causal execution on `t + 1`,
 * exits when `ANY` (`||`) exit rule or ATR/time stop triggers, and scores the
 * resulting equity curve through the identical kill-gate scorecard pipeline.
 */
import React, { useMemo, useState } from "react";
import { Plus, Trash2, Play, Save, Sparkles, Search } from "lucide-react";
import type {
  CustomStrategyRecord,
  DslComparator,
  DslCondition,
  DslIndicatorDef,
  DslOperand,
  DslStrategySpec,
  IndicatorCatalogEntry,
} from "../types";

/**
 * Props passed from `FalsificationPanel` to `StrategyBuilder`.
 */
interface StrategyBuilderProps {
  /** Active blinded vault ID where the DSL strategy will be tested. */
  vaultId: string;
  /** Active ticker symbol displayed on the `Save & Run` button. */
  symbol: string;
  /** Active Polars resampling interval (`"5m"` .. `"1mo"`). */
  timeframe: string;
  /** Complete Rust / TA-Lib / Lab indicator catalog available for alias bindings. */
  indicatorCatalog: IndicatorCatalogEntry[];
  /** Custom DSL strategies previously saved to SQLite (`GET /api/custom-strategies`). */
  savedStrategies: CustomStrategyRecord[];
  /** Built-in starter DSL strategy templates supplied by the Rust backend. */
  presets: DslStrategySpec[];
  /** `true` while a falsification run is executing on the backend. */
  loading: boolean;
  /** Persists the current `DslStrategySpec` to SQLite without running a backtest. */
  onSaveSpec: (spec: DslStrategySpec) => Promise<void>;
  /** Deletes a saved custom DSL strategy from SQLite by ID. */
  onDeleteSpec: (id: string) => Promise<void>;
  /** Runs (and optionally saves) the `DslStrategySpec` through Rust's kill-gate engine. */
  onRunSpec: (spec: DslStrategySpec, save: boolean) => Promise<void>;
}

/** Relational and causal crossover operators supported by the Rust DSL rule evaluator. */
const COMPARATORS: { value: DslComparator; label: string }[] = [
  { value: "crosses_above", label: "crosses above" },
  { value: "crosses_below", label: "crosses below" },
  { value: "gt", label: ">" },
  { value: "gte", label: ">=" },
  { value: "lt", label: "<" },
  { value: "lte", label: "<=" },
];

/** Raw OHLCV bar fields selectable when an operand uses `kind: "price"`. */
const PRICE_FIELDS: Array<"close" | "open" | "high" | "low" | "volume"> = [
  "close",
  "open",
  "high",
  "low",
  "volume",
];

/**
 * Generates a clean starter `DslStrategySpec` pre-populated with a classic
 * 12/26 EMA crossover template, 2.5x ATR protective stop, and realistic friction.
 */
function emptySpec(): DslStrategySpec {
  return {
    id: `custom_strat_${Date.now().toString().slice(-5)}`,
    name: "New Custom Strategy",
    description: "",
    allow_short: false,
    position_size: 1.0,
    atr_period: 14,
    atr_stop_mult: 2.5,
    atr_tp_mult: 0.0,
    max_holding_bars: 0,
    slippage_bps: 3.0,
    commission_bps: 1.0,
    indicators: [
      {
        alias: "ema_fast",
        indicator_id: "talib_ema",
        params: { timeperiod: 12 },
        series_index: 0,
      },
      {
        alias: "ema_slow",
        indicator_id: "talib_ema",
        params: { timeperiod: 26 },
        series_index: 0,
      },
    ],
    entry_long: [
      {
        left: { kind: "indicator", alias: "ema_fast" },
        op: "crosses_above",
        right: { kind: "indicator", alias: "ema_slow" },
      },
    ],
    exit_long: [
      {
        left: { kind: "indicator", alias: "ema_fast" },
        op: "crosses_below",
        right: { kind: "indicator", alias: "ema_slow" },
      },
    ],
    entry_short: [],
    exit_short: [],
  };
}

/**
 * Interactive AST editor for authoring, saving, and falsifying custom DSL strategies.
 */
export const StrategyBuilder: React.FC<StrategyBuilderProps> = ({
  vaultId,
  symbol,
  timeframe,
  indicatorCatalog,
  savedStrategies,
  presets,
  loading,
  onSaveSpec,
  onDeleteSpec,
  onRunSpec,
}) => {
  // Deep-clone the initial preset so edits never mutate parent catalog props in place
  const [spec, setSpec] = useState<DslStrategySpec>(() =>
    presets[0] ? structuredClone(presets[0]) : emptySpec(),
  );
  // Indicator search filter, pending catalog ID, and pending alias input for new bindings
  const [indSearch, setIndSearch] = useState("");
  const [newIndId, setNewIndId] = useState("talib_ema");
  const [newAlias, setNewAlias] = useState("ind_1");
  // Transient confirmation banner shown after explicitly clicking "Save"
  const [saveMsg, setSaveMsg] = useState<string | null>(null);

  // Filter full indicator catalog by ID, display name, or category for the binding picker
  const filteredInds = useMemo(() => {
    const q = indSearch.trim().toLowerCase();
    if (!q) return indicatorCatalog;
    return indicatorCatalog.filter(
      (c) =>
        c.id.toLowerCase().includes(q) ||
        c.name.toLowerCase().includes(q) ||
        c.category.toLowerCase().includes(q),
    );
  }, [indicatorCatalog, indSearch]);

  // Fallback to first matching catalog entry whenever search narrows out `newIndId`
  const effectiveNewIndId = filteredInds.some((c) => c.id === newIndId)
    ? newIndId
    : filteredInds[0]?.id || "";

  // Extract list of bound indicator aliases available to rule operand dropdowns
  const aliasOptions = useMemo(
    () => spec.indicators.map((i) => i.alias),
    [spec.indicators],
  );

  /**
   * Binds a new indicator from the catalog into `spec.indicators` under a sanitized,
   * collision-free identifier alias initialized with its schema default parameters.
   */
  const handleAddIndicator = () => {
    const entry = indicatorCatalog.find((c) => c.id === effectiveNewIndId);
    if (!entry) return;
    let alias = newAlias.trim().replace(/[^a-zA-Z0-9_]/g, "_");
    if (!alias || spec.indicators.some((i) => i.alias === alias)) {
      alias = `${entry.id.replace(/^talib_/, "")}_${spec.indicators.length + 1}`;
    }
    const defaults: Record<string, unknown> = {};
    for (const ps of entry.param_schema) {
      defaults[ps.key] = ps.default_value;
    }
    const nextInd: DslIndicatorDef = {
      alias,
      indicator_id: entry.id,
      params: defaults,
      series_index: 0,
    };
    setSpec((prev) => ({
      ...prev,
      indicators: [...prev.indicators, nextInd],
    }));
    setNewAlias(`ind_${spec.indicators.length + 2}`);
  };

  /**
   * Removes an indicator binding from `spec.indicators` by its alias.
   */
  const handleRemoveIndicator = (alias: string) => {
    setSpec((prev) => ({
      ...prev,
      indicators: prev.indicators.filter((i) => i.alias !== alias),
    }));
  };

  /**
   * Updates a numeric hyperparameter on a bound `DslIndicatorDef` identified by `alias`.
   */
  const handleUpdateIndParam = (
    alias: string,
    key: string,
    value: unknown,
  ) => {
    setSpec((prev) => ({
      ...prev,
      indicators: prev.indicators.map((i) =>
        i.alias === alias
          ? { ...i, params: { ...i.params, [key]: value } }
          : i,
      ),
    }));
  };

  /**
   * Selects which output curve index (`0`, `1`, `2`, ...) to read from multi-series
   * indicators such as Bollinger Bands or MACD.
   */
  const handleUpdateIndSeriesIdx = (alias: string, seriesIdx: number) => {
    setSpec((prev) => ({
      ...prev,
      indicators: prev.indicators.map((i) =>
        i.alias === alias ? { ...i, series_index: Math.max(0, seriesIdx) } : i,
      ),
    }));
  };

  /**
   * Renders a two-part operand editor allowing either side of a rule condition
   * to switch between a bound indicator alias, an OHLCV price field, or a constant.
   */
  const renderOperandEditor = (
    op: DslOperand,
    onChange: (next: DslOperand) => void,
  ) => {
    return (
      <div style={{ display: "flex", gap: 4, flex: 1, minWidth: 0 }}>
        <select
          className="select-input"
          style={{ width: 68, padding: "3px 4px", fontSize: 10 }}
          value={op.kind}
          onChange={(e) => {
            const k = e.target.value;
            if (k === "price") onChange({ kind: "price", field: "close" });
            else if (k === "indicator")
              onChange({
                kind: "indicator",
                alias: aliasOptions[0] || "ema_fast",
              });
            else onChange({ kind: "constant", value: 50 });
          }}
        >
          <option value="indicator">Ind</option>
          <option value="price">Price</option>
          <option value="constant">Const</option>
        </select>

        {op.kind === "price" && (
          <select
            className="select-input mono"
            style={{ flex: 1, padding: "3px 4px", fontSize: 10 }}
            value={op.field}
            onChange={(e) =>
              onChange({
                kind: "price",
                field: e.target.value as "open" | "high" | "low" | "close" | "volume",
              })
            }
          >
            {PRICE_FIELDS.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        )}

        {op.kind === "indicator" && (
          <select
            className="select-input mono"
            style={{ flex: 1, padding: "3px 4px", fontSize: 10 }}
            value={op.alias}
            onChange={(e) =>
              onChange({ kind: "indicator", alias: e.target.value })
            }
          >
            {aliasOptions.length === 0 ? (
              <option value="">(add indicator)</option>
            ) : (
              aliasOptions.map((a) => (
                <option key={a} value={a}>
                  {a}
                </option>
              ))
            )}
          </select>
        )}

        {op.kind === "constant" && (
          <input
            type="number"
            className="text-input mono"
            style={{ flex: 1, padding: "3px 5px", fontSize: 10, width: 55 }}
            step="any"
            value={op.value}
            onChange={(e) =>
              onChange({
                kind: "constant",
                value: parseFloat(e.target.value) || 0,
              })
            }
          />
        )}
      </div>
    );
  };

  /**
   * Renders an editable list of `DslCondition` predicates for one of the four
   * signal buckets (`entry_long`, `exit_long`, `entry_short`, `exit_short`).
   */
  const renderRuleList = (
    title: string,
    field: "entry_long" | "exit_long" | "entry_short" | "exit_short",
    hint: string,
  ) => {
    const rules = spec[field];
    const addRule = () => {
      const defLeft: DslOperand = aliasOptions[0]
        ? { kind: "indicator", alias: aliasOptions[0] }
        : { kind: "price", field: "close" };
      const defRight: DslOperand = aliasOptions[1]
        ? { kind: "indicator", alias: aliasOptions[1] }
        : { kind: "constant", value: 50 };
      const next: DslCondition = {
        left: defLeft,
        op: "gt",
        right: defRight,
      };
      setSpec((prev) => ({ ...prev, [field]: [...prev[field], next] }));
    };

    return (
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: 6,
          paddingTop: 6,
          borderTop: "1px solid #1f2937",
        }}
      >
        <div className="param-head">
          <span style={{ fontWeight: 600, color: "#e2e8f0" }}>
            {title} <span style={{ color: "#64748b", fontWeight: 400 }}>({hint})</span>
          </span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={addRule}
          >
            <Plus size={11} /> Rule
          </button>
        </div>

        {rules.length === 0 ? (
          <div style={{ fontSize: 10, color: "#64748b" }}>No rules configured.</div>
        ) : (
          rules.map((rule, idx) => (
            <div
              key={idx}
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 4,
                padding: 6,
                borderRadius: 6,
                background: "#0f172a",
                border: "1px solid #1e293b",
              }}
            >
              <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                {renderOperandEditor(rule.left, (nextLeft) =>
                  setSpec((prev) => ({
                    ...prev,
                    [field]: prev[field].map((r, i) =>
                      i === idx ? { ...r, left: nextLeft } : r,
                    ),
                  })),
                )}
                <button
                  type="button"
                  className="btn btn-sm btn-danger"
                  title="Remove Rule"
                  onClick={() =>
                    setSpec((prev) => ({
                      ...prev,
                      [field]: prev[field].filter((_, i) => i !== idx),
                    }))
                  }
                >
                  <Trash2 size={10} />
                </button>
              </div>
              <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                <select
                  className="select-input mono"
                  style={{ width: 105, padding: "3px 4px", fontSize: 10, color: "#f59e0b" }}
                  value={rule.op}
                  onChange={(e) =>
                    setSpec((prev) => ({
                      ...prev,
                      [field]: prev[field].map((r, i) =>
                        i === idx
                          ? { ...r, op: e.target.value as DslComparator }
                          : r,
                      ),
                    }))
                  }
                >
                  {COMPARATORS.map((c) => (
                    <option key={c.value} value={c.value}>
                      {c.label}
                    </option>
                  ))}
                </select>
                {renderOperandEditor(rule.right, (nextRight) =>
                  setSpec((prev) => ({
                    ...prev,
                    [field]: prev[field].map((r, i) =>
                      i === idx ? { ...r, right: nextRight } : r,
                    ),
                  })),
                )}
              </div>
            </div>
          ))
        )}
      </div>
    );
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {/* Preset & Saved loader */}
      <div className="card">
        <div className="card-header">
          <span className="card-title" style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Sparkles size={14} color="#f59e0b" />
            Causal Rule Strategy Builder (Zero Recompile)
          </span>
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setSpec(emptySpec())}
          >
            + Blank
          </button>
          {presets.map((p) => (
            <button
              key={p.id}
              type="button"
              className="btn btn-sm"
              onClick={() => setSpec(structuredClone(p))}
            >
              Preset: {p.name.split(" ")[0]}
            </button>
          ))}
        </div>

        {savedStrategies.length > 0 && (
          <div style={{ display: "flex", flexDirection: "column", gap: 4, paddingTop: 4 }}>
            <div style={{ fontSize: 10, color: "#94a3b8" }}>
              Saved Custom Strategies ({savedStrategies.length}):
            </div>
            {savedStrategies.map((rec) => (
              <div
                key={rec.id}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 6,
                  padding: "4px 6px",
                  borderRadius: 5,
                  background: "#0f172a",
                  border: "1px solid #1e293b",
                  fontSize: 11,
                }}
              >
                <button
                  type="button"
                  style={{
                    background: "none",
                    border: "none",
                    color: "#e2e8f0",
                    cursor: "pointer",
                    textAlign: "left",
                    flex: 1,
                    fontSize: 11,
                  }}
                  onClick={() => setSpec(structuredClone(rec.spec))}
                >
                  <strong>{rec.name}</strong>{" "}
                  <span className="mono" style={{ fontSize: 9, color: "#64748b" }}>
                    ({rec.id})
                  </span>
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-danger"
                  title="Delete saved strategy"
                  onClick={() => onDeleteSpec(rec.id)}
                >
                  <Trash2 size={10} />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Metadata & Risk Controls */}
      <div className="card">
        <div className="param-row">
          <span className="param-head">Strategy Name</span>
          <input
            type="text"
            className="text-input"
            value={spec.name}
            onChange={(e) => {
              const name = e.target.value;
              setSpec((prev) => ({
                ...prev,
                name,
                id: `custom_${name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "strat"}`,
              }));
            }}
          />
        </div>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr 1fr",
            gap: 6,
          }}
        >
          <label className="param-row">
            <span className="param-head">ATR Stop x</span>
            <input
              type="number"
              className="text-input mono"
              step={0.25}
              min={0}
              max={10}
              value={spec.atr_stop_mult}
              onChange={(e) =>
                setSpec((p) => ({
                  ...p,
                  atr_stop_mult: parseFloat(e.target.value) || 0,
                }))
              }
            />
          </label>
          <label className="param-row">
            <span className="param-head">ATR TP x</span>
            <input
              type="number"
              className="text-input mono"
              step={0.25}
              min={0}
              max={15}
              value={spec.atr_tp_mult}
              onChange={(e) =>
                setSpec((p) => ({
                  ...p,
                  atr_tp_mult: parseFloat(e.target.value) || 0,
                }))
              }
            />
          </label>
          <label className="param-row">
            <span className="param-head">Max Hold</span>
            <input
              type="number"
              className="text-input mono"
              min={0}
              max={500}
              value={spec.max_holding_bars}
              onChange={(e) =>
                setSpec((p) => ({
                  ...p,
                  max_holding_bars: parseInt(e.target.value, 10) || 0,
                }))
              }
            />
          </label>
          <label className="param-row">
            <span className="param-head">Size (0-1)</span>
            <input
              type="number"
              className="text-input mono"
              step={0.1}
              min={0.1}
              max={1.0}
              value={spec.position_size}
              onChange={(e) =>
                setSpec((p) => ({
                  ...p,
                  position_size: parseFloat(e.target.value) || 1.0,
                }))
              }
            />
          </label>
          <label className="param-row">
            <span className="param-head">Slip (bps)</span>
            <input
              type="number"
              className="text-input mono"
              step={0.5}
              min={0.5}
              value={spec.slippage_bps}
              onChange={(e) =>
                setSpec((p) => ({
                  ...p,
                  slippage_bps: parseFloat(e.target.value) || 1.0,
                }))
              }
            />
          </label>
          <label
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              fontSize: 10,
              color: "#94a3b8",
              paddingTop: 14,
            }}
          >
            <span>Shorts</span>
            <input
              type="checkbox"
              checked={spec.allow_short}
              onChange={(e) =>
                setSpec((p) => ({ ...p, allow_short: e.target.checked }))
              }
            />
          </label>
        </div>

        {/* Indicator Aliases */}
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 6,
            paddingTop: 6,
            borderTop: "1px solid #1f2937",
          }}
        >
          <div className="param-head">
            <span style={{ fontWeight: 600, color: "#e2e8f0" }}>
              Indicators ({spec.indicators.length}) — Any of {indicatorCatalog.length}
            </span>
          </div>

          <div style={{ display: "flex", gap: 4, alignItems: "center", position: "relative" }}>
            <Search
              size={11}
              color="#64748b"
              style={{ position: "absolute", left: 7, pointerEvents: "none" }}
            />
            <input
              type="text"
              className="text-input"
              style={{ paddingLeft: 22, flex: 1, fontSize: 10 }}
              placeholder="Search TA-Lib / Lab indicator..."
              value={indSearch}
              onChange={(e) => setIndSearch(e.target.value)}
            />
            <input
              type="text"
              className="text-input mono"
              style={{ width: 78, fontSize: 10 }}
              placeholder="alias"
              value={newAlias}
              onChange={(e) => setNewAlias(e.target.value)}
            />
          </div>

          <div style={{ display: "flex", gap: 4 }}>
            <select
              className="select-input"
              style={{ flex: 1, fontSize: 10 }}
              value={effectiveNewIndId}
              onChange={(e) => setNewIndId(e.target.value)}
            >
              {filteredInds.slice(0, 120).map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={handleAddIndicator}
            >
              <Plus size={11} /> Add
            </button>
          </div>

          {spec.indicators.map((ind) => {
            const cat = indicatorCatalog.find((c) => c.id === ind.indicator_id);
            return (
              <div
                key={ind.alias}
                style={{
                  padding: 6,
                  borderRadius: 6,
                  background: "#0f172a",
                  border: "1px solid #1e293b",
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    fontSize: 11,
                  }}
                >
                  <span className="mono" style={{ color: "#38bdf8" }}>
                    {ind.alias}{" "}
                    <span style={{ color: "#64748b", fontSize: 10 }}>
                      = {ind.indicator_id} [s{ind.series_index}]
                    </span>
                  </span>
                  <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                    <input
                      type="number"
                      className="text-input mono"
                      title="Output series index (0=first, 1=second, etc.)"
                      style={{ width: 42, padding: "2px 4px", fontSize: 10 }}
                      min={0}
                      max={6}
                      value={ind.series_index}
                      onChange={(e) =>
                        handleUpdateIndSeriesIdx(
                          ind.alias,
                          parseInt(e.target.value, 10) || 0,
                        )
                      }
                    />
                    <button
                      type="button"
                      className="btn btn-sm btn-danger"
                      onClick={() => handleRemoveIndicator(ind.alias)}
                    >
                      <Trash2 size={10} />
                    </button>
                  </div>
                </div>

                {cat && cat.param_schema.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                    {cat.param_schema.slice(0, 4).map((ps) => {
                      if (ps.param_type.kind !== "int" && ps.param_type.kind !== "float") {
                        return null;
                      }
                      const cur = Number(ind.params[ps.key] ?? ps.default_value);
                      return (
                        <label
                          key={ps.key}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: 4,
                            fontSize: 10,
                            color: "#94a3b8",
                          }}
                        >
                          <span>{ps.key}:</span>
                          <input
                            type="number"
                            className="text-input mono"
                            style={{ width: 54, padding: "2px 4px", fontSize: 10 }}
                            step={ps.param_type.step}
                            value={cur}
                            onChange={(e) =>
                              handleUpdateIndParam(
                                ind.alias,
                                ps.key,
                                ps.param_type.kind === "int"
                                  ? parseInt(e.target.value, 10) || 0
                                  : parseFloat(e.target.value) || 0,
                              )
                            }
                          />
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Rule Groups */}
        {renderRuleList("Entry Long", "entry_long", "ALL must match")}
        {renderRuleList("Exit Long", "exit_long", "ANY exits + ATR stop")}
        {spec.allow_short && (
          <>
            {renderRuleList("Entry Short", "entry_short", "ALL must match")}
            {renderRuleList("Exit Short", "exit_short", "ANY exits + ATR stop")}
          </>
        )}

        {saveMsg && (
          <div style={{ fontSize: 11, color: "#10b981" }}>{saveMsg}</div>
        )}

        <div style={{ display: "flex", gap: 6, paddingTop: 4 }}>
          <button
            type="button"
            className="btn"
            style={{ flex: 1, justifyContent: "center" }}
            disabled={loading}
            onClick={async () => {
              setSaveMsg(null);
              await onSaveSpec(spec);
              setSaveMsg(`Saved '${spec.name}' to SQLite.`);
            }}
          >
            <Save size={12} />
            Save
          </button>
          <button
            type="button"
            className="btn btn-primary"
            style={{ flex: 2, justifyContent: "center" }}
            disabled={loading || !vaultId || !symbol}
            onClick={async () => {
              setSaveMsg(null);
              await onRunSpec(spec, true);
            }}
          >
            <Play size={12} />
            {loading
              ? "Running DSL..."
              : `Save & Run (${symbol} · ${timeframe})`}
          </button>
        </div>
      </div>
    </div>
  );
};
