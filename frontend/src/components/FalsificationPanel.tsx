/**
 * Right-drawer strategy falsification runner, MCP hub, and kill-gate scorecard inspector.
 *
 * Plain English:
 * Serves as the scientific audit center of the Pyrite workbench. Researchers use
 * this panel to pre-register economic hypotheses with fixed trial caps, run
 * compiled pure-Rust strategies or custom DSL rule sets, import legacy
 * `build-A-bot` artifacts, connect external LLM/ML agents via Pyrite's native
 * MCP server, inspect statistical kill-gate verdicts, and investigate drawdowns.
 *
 * Mechanism:
 * - Coordinates four sub-modes (`"native"`, `"builder"`, `"artifact"`, `"mcp"`),
 *   all of which normalize their outputs into `FalsificationResultView` (`activeResult`).
 * - Tracks multiple-testing discipline: every run charges the vault's SQLite
 *   trial ledger (`dsr_n_trials` in Bailey-Lopez de Prado Deflated Sharpe Ratio)
 *   and optionally decrements a pre-registered `HypothesisRecord` budget.
 * - Renders the full multi-stage falsification audit: `SURVIVED_IS_GATES` vs.
 *   `KILL` banner, zero-lookahead `CanaryAuditReport`, 8 key risk/overfitting
 *   metrics (including 2x friction Sharpe and CSCV PBO), individual gate checks,
 *   walk-forward fold table, 4-block chronological regime concentration bars,
 *   `DropInvestigator`, and one-click reloadable SQLite `Recent Runs`.
 */
import React, { useEffect, useState } from "react";
import {
  FlaskConical,
  Play,
  FileSpreadsheet,
  ShieldAlert,
  ShieldCheck,
  X,
  Cpu,
  Copy,
  Check,
  RefreshCw,
} from "lucide-react";
import { DropInvestigator } from "./DropInvestigator";
import { StrategyBuilder } from "./StrategyBuilder";
import type {
  ArtifactCatalogEntry,
  CustomStrategyRecord,
  DslStrategySpec,
  FalsificationResultView,
  HypothesisRecord,
  IndicatorCatalogEntry,
  McpInfo,
  ParamSchema,
  StrategyRunSummary,
  StrategySpecMeta,
} from "../types";

/**
 * Props passed from `App` to `FalsificationPanel`.
 */
interface FalsificationPanelProps {
  /** Active blinded vault ID (`dataset_id`). */
  vaultId: string;
  /** Active ticker symbol under inspection. */
  symbol: string;
  /** Active Polars resampling interval (`"5m"` .. `"1mo"`). */
  timeframe: string;
  /** Catalog of compiled pure-Rust falsification strategies (`GET /api/strategies/catalog`). */
  strategies: StrategySpecMeta[];
  /** Full indicator catalog forwarded to `StrategyBuilder` for DSL alias binding. */
  indicatorCatalog: IndicatorCatalogEntry[];
  /** User-authored custom DSL strategies saved in SQLite. */
  customStrategies: CustomStrategyRecord[];
  /** Built-in starter DSL strategy templates. */
  dslPresets: DslStrategySpec[];
  /** Pre-registered hypotheses and trial budgets stored in SQLite. */
  hypotheses: HypothesisRecord[];
  /** Transport endpoints and tool list for Pyrite's built-in Rust MCP server. */
  mcpInfo: McpInfo | null;
  /** Read-only legacy `build-A-bot` artifacts discovered in `experiments/`. */
  artifacts: ArtifactCatalogEntry[];
  /** Recent cached SQLite experiment runs (native, DSL, and MCP external ML models). */
  recentRuns: StrategyRunSummary[];
  /** Currently plotted falsification run and scorecard, or `null` if none active. */
  activeResult: FalsificationResultView | null;
  /** `true` while a Rust backtest, DSL run, or artifact import is in flight. */
  loading: boolean;
  /** Latest falsification error message from the backend, or `null`. */
  error: string | null;
  /** Triggers `POST /api/falsification/run` for a compiled pure-Rust strategy. */
  onRunStrategy: (payload: {
    strategy_id: string;
    params: Record<string, unknown>;
    slippage_bps: number;
    commission_bps: number;
    n_folds: number;
    hypothesis_id?: string;
  }) => void;
  /** Pre-registers a new economic thesis and trial cap via `POST /api/hypotheses`. */
  onOpenHypothesis: (payload: {
    title: string;
    thesis: string;
    trial_budget: number;
  }) => Promise<void>;
  /** Saves a custom `DslStrategySpec` to SQLite without executing a run. */
  onSaveCustomStrategy: (spec: DslStrategySpec) => Promise<void>;
  /** Deletes a saved custom DSL strategy from SQLite. */
  onDeleteCustomStrategy: (id: string) => Promise<void>;
  /** Executes (and optionally saves) a custom `DslStrategySpec` in Rust. */
  onRunCustomStrategy: (spec: DslStrategySpec, save: boolean) => Promise<void>;
  /** Loads and scores a read-only legacy artifact from `experiments/`. */
  onLoadArtifact: (artifactId: string) => void;
  /** Reloads a cached native, DSL, or MCP-submitted external ML experiment from SQLite. */
  onLoadStoredRun: (runId: string) => void;
  /** Re-syncs SQLite runs, hypotheses, custom DSL specs, and MCP-pinned drawings. */
  onRefreshExternal: () => void;
  /** Clears the active falsification overlay and equity/ML sub-panes from `ChartCanvas`. */
  onClearResult: () => void;
}

/**
 * Tabbed falsification runner, hypothesis ledger UI, MCP connection card, and scorecard view.
 */
export const FalsificationPanel: React.FC<FalsificationPanelProps> = ({
  vaultId,
  symbol,
  timeframe,
  strategies,
  indicatorCatalog,
  customStrategies,
  dslPresets,
  hypotheses,
  mcpInfo,
  artifacts,
  recentRuns,
  activeResult,
  loading,
  error,
  onRunStrategy,
  onOpenHypothesis,
  onSaveCustomStrategy,
  onDeleteCustomStrategy,
  onRunCustomStrategy,
  onLoadArtifact,
  onLoadStoredRun,
  onRefreshExternal,
  onClearResult,
}) => {
  // Active sub-mode inside the Falsification drawer (`Run` | `Builder` | `Artifacts` | `MCP`)
  const [mode, setMode] = useState<"native" | "builder" | "artifact" | "mcp">(
    "native",
  );
  // Selected native Rust strategy ID, hyperparameter values, friction overrides, and WF fold count
  const [strategyId, setStrategyId] = useState<string>("");
  const [params, setParams] = useState<Record<string, unknown>>({});
  const [slippageBps, setSlippageBps] = useState<number>(2.0);
  const [commissionBps, setCommissionBps] = useState<number>(0.5);
  const [nFolds, setNFolds] = useState<number>(4);
  // Selected read-only legacy artifact ID
  const [selectedArtifactId, setSelectedArtifactId] = useState<string>("");
  // Hypothesis pre-registration selector & inline creation form state
  const [selectedHypId, setSelectedHypId] = useState<string>("");
  const [showNewHyp, setShowNewHyp] = useState(false);
  const [newHypTitle, setNewHypTitle] = useState("");
  const [newHypThesis, setNewHypThesis] = useState("");
  const [newHypBudget, setNewHypBudget] = useState(20);
  // Tracks which MCP config snippet button (`"http"` or `"stdio"`) was just copied
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  // Resolve currently selected native strategy descriptor (defaulting to first catalog entry)
  const activeStrat =
    strategies.find((s) => s.id === strategyId) || strategies[0];

  // Hydrate default hyperparameters and friction assumptions whenever the selected native strategy changes
  useEffect(() => {
    if (!activeStrat) return;
    if (!strategyId) setStrategyId(activeStrat.id);
    const defaults: Record<string, unknown> = {};
    for (const ps of activeStrat.param_schema) {
      defaults[ps.key] = ps.default_value;
    }
    setParams(defaults);
    setSlippageBps(activeStrat.default_friction.slippage_bps);
    setCommissionBps(activeStrat.default_friction.commission_bps);
  }, [activeStrat?.id]);

  // Pre-select the first discovered legacy artifact once the catalog finishes loading
  useEffect(() => {
    if (!selectedArtifactId && artifacts.length > 0) {
      setSelectedArtifactId(artifacts[0].id);
    }
  }, [artifacts, selectedArtifactId]);

  /**
   * Copies an MCP endpoint URL or JSON config snippet to the clipboard and flashes
   * a checkmark confirmation for 1.5 seconds.
   */
  const copyText = (key: string, text: string) => {
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1500);
  };

  /**
   * Renders a dynamic slider (`int` / `float`) or checkbox (`bool`) control for
   * a native Rust strategy's `ParamSchema` entry.
   */
  const renderParam = (ps: ParamSchema) => {
    const val = params[ps.key] ?? ps.default_value;
    const pt = ps.param_type;
    if (pt.kind === "int" || pt.kind === "float") {
      const n = Number(val ?? ps.default_value);
      return (
        <div key={ps.key} className="param-row">
          <div className="param-head">
            <span title={ps.description}>{ps.label}</span>
            <span className="mono">{pt.kind === "float" ? n.toFixed(2) : n}</span>
          </div>
          <input
            type="range"
            min={pt.min}
            max={pt.max}
            step={pt.step}
            value={n}
            onChange={(e) =>
              setParams((prev) => ({
                ...prev,
                [ps.key]:
                  pt.kind === "int"
                    ? parseInt(e.target.value, 10)
                    : parseFloat(e.target.value),
              }))
            }
          />
        </div>
      );
    }
    if (pt.kind === "bool") {
      return (
        <label
          key={ps.key}
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            fontSize: 11,
            color: "#94a3b8",
          }}
        >
          <span>{ps.label}</span>
          <input
            type="checkbox"
            checked={Boolean(val)}
            onChange={(e) =>
              setParams((prev) => ({ ...prev, [ps.key]: e.target.checked }))
            }
          />
        </label>
      );
    }
    return null;
  };

  const sc = activeResult?.scorecard;

  // Ready-to-paste `mcpServers` JSON block for Claude Desktop, Antigravity, or opencode
  const stdioConfigSnippet = mcpInfo
    ? JSON.stringify(
        {
          mcpServers: {
            pyrite: {
              command: mcpInfo.stdio_command,
              args: mcpInfo.stdio_args,
            },
          },
        },
        null,
        2,
      )
    : "";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      {/* Sub-mode switcher */}
      <div className="tf-group" style={{ width: "100%" }}>
        <button
          type="button"
          className={`tf-btn ${mode === "native" ? "active" : ""}`}
          style={{ flex: 1, padding: "6px 4px" }}
          onClick={() => setMode("native")}
        >
          Run ({strategies.length})
        </button>
        <button
          type="button"
          className={`tf-btn ${mode === "builder" ? "active" : ""}`}
          style={{ flex: 1, padding: "6px 4px" }}
          onClick={() => setMode("builder")}
        >
          Builder
        </button>
        <button
          type="button"
          className={`tf-btn ${mode === "artifact" ? "active" : ""}`}
          style={{ flex: 1, padding: "6px 4px" }}
          onClick={() => setMode("artifact")}
        >
          Artifacts
        </button>
        <button
          type="button"
          className={`tf-btn ${mode === "mcp" ? "active" : ""}`}
          style={{ flex: 1, padding: "6px 4px" }}
          onClick={() => setMode("mcp")}
        >
          MCP
        </button>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {/* Hypothesis Pre-Registration & Trial Budget Strip */}
      <div className="card" style={{ padding: "8px 10px" }}>
        <div className="param-head">
          <span style={{ fontWeight: 600, color: "#cbd5e1", fontSize: 11 }}>
            Hypothesis Budget ({hypotheses.length})
          </span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setShowNewHyp((v) => !v)}
          >
            {showNewHyp ? "Cancel" : "+ Open Thesis"}
          </button>
        </div>

        <select
          className="select-input mono"
          style={{ fontSize: 10 }}
          value={selectedHypId}
          onChange={(e) => setSelectedHypId(e.target.value)}
        >
          <option value="">(Unlinked exploratory trial — still increments vault DSR N)</option>
          {hypotheses.map((h) => (
            <option key={h.hypothesis_id} value={h.hypothesis_id}>
              [{h.status} {h.trials_used}/{h.trial_budget}] {h.title}
            </option>
          ))}
        </select>

        {showNewHyp && (
          <div style={{ display: "flex", flexDirection: "column", gap: 5, paddingTop: 4 }}>
            <input
              type="text"
              className="text-input"
              style={{ fontSize: 11 }}
              placeholder="Hypothesis title (e.g. Vol-Gated Mean Reversion)"
              value={newHypTitle}
              onChange={(e) => setNewHypTitle(e.target.value)}
            />
            <input
              type="text"
              className="text-input"
              style={{ fontSize: 11 }}
              placeholder="Economic thesis (min 8 chars)..."
              value={newHypThesis}
              onChange={(e) => setNewHypThesis(e.target.value)}
            />
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <span style={{ fontSize: 10, color: "#94a3b8" }}>Trial cap:</span>
              <input
                type="number"
                className="text-input mono"
                style={{ width: 64, fontSize: 11 }}
                min={1}
                max={100}
                value={newHypBudget}
                onChange={(e) => setNewHypBudget(parseInt(e.target.value, 10) || 20)}
              />
              <button
                type="button"
                className="btn btn-primary btn-sm"
                style={{ marginLeft: "auto" }}
                disabled={!newHypTitle.trim() || newHypThesis.trim().length < 8}
                onClick={async () => {
                  await onOpenHypothesis({
                    title: newHypTitle.trim(),
                    thesis: newHypThesis.trim(),
                    trial_budget: newHypBudget,
                  });
                  setNewHypTitle("");
                  setNewHypThesis("");
                  setShowNewHyp(false);
                }}
              >
                Lock Thesis
              </button>
            </div>
          </div>
        )}
      </div>

      {mode === "native" && activeStrat && (
        <div className="card">
          <div className="card-header">
            <span
              className="card-title"
              style={{ display: "flex", alignItems: "center", gap: 6 }}
            >
              <FlaskConical size={14} color="#f59e0b" />
              Pure-Rust Falsification Runner
            </span>
          </div>

          <select
            className="select-input"
            value={activeStrat.id}
            onChange={(e) => setStrategyId(e.target.value)}
          >
            {strategies.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>

          <div style={{ fontSize: 11, color: "#94a3b8", lineHeight: 1.4 }}>
            {activeStrat.description}
          </div>
          <div className="mono" style={{ fontSize: 10, color: "#64748b" }}>
            Blueprint: {activeStrat.reference_blueprint}
          </div>

          {activeStrat.param_schema.map(renderParam)}

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr 1fr",
              gap: 6,
              paddingTop: 4,
              borderTop: "1px solid #1f2937",
            }}
          >
            <label className="param-row">
              <span className="param-head">Slip (bps)</span>
              <input
                type="number"
                className="text-input mono"
                step={0.5}
                min={0}
                value={slippageBps}
                onChange={(e) => setSlippageBps(parseFloat(e.target.value) || 0)}
              />
            </label>
            <label className="param-row">
              <span className="param-head">Comm (bps)</span>
              <input
                type="number"
                className="text-input mono"
                step={0.5}
                min={0}
                value={commissionBps}
                onChange={(e) =>
                  setCommissionBps(parseFloat(e.target.value) || 0)
                }
              />
            </label>
            <label className="param-row">
              <span className="param-head">WF Folds</span>
              <input
                type="number"
                className="text-input mono"
                min={2}
                max={8}
                value={nFolds}
                onChange={(e) => setNFolds(parseInt(e.target.value, 10) || 4)}
              />
            </label>
          </div>

          <button
            type="button"
            className="btn btn-primary"
            style={{ justifyContent: "center", padding: "8px 12px" }}
            disabled={loading || !vaultId || !symbol}
            onClick={() =>
              onRunStrategy({
                strategy_id: activeStrat.id,
                params,
                slippage_bps: slippageBps,
                commission_bps: commissionBps,
                n_folds: nFolds,
                hypothesis_id: selectedHypId || undefined,
              })
            }
          >
            <Play size={13} />
            {loading
              ? "Running Rust Kill Gates..."
              : `Run Falsification (${vaultId} · ${symbol} · ${timeframe})`}
          </button>
        </div>
      )}

      {mode === "builder" && (
        <StrategyBuilder
          vaultId={vaultId}
          symbol={symbol}
          timeframe={timeframe}
          indicatorCatalog={indicatorCatalog}
          savedStrategies={customStrategies}
          presets={dslPresets}
          loading={loading}
          onSaveSpec={onSaveCustomStrategy}
          onDeleteSpec={onDeleteCustomStrategy}
          onRunSpec={onRunCustomStrategy}
        />
      )}

      {mode === "artifact" && (
        <div className="card">
          <div className="card-header">
            <span
              className="card-title"
              style={{ display: "flex", alignItems: "center", gap: 6 }}
            >
              <FileSpreadsheet size={14} color="#22d3ee" />
              Read-Only Legacy Artifact Importer
            </span>
          </div>
          <div style={{ fontSize: 11, color: "#94a3b8", lineHeight: 1.4 }}>
            Imports build-A-bot trial ledger runs, Parquet trade logs, and standardized JSON files from <code>experiments/</code> with zero Python execution.
          </div>
          <select
            className="select-input"
            value={selectedArtifactId}
            onChange={(e) => setSelectedArtifactId(e.target.value)}
          >
            {artifacts.map((a) => (
              <option key={a.id} value={a.id}>
                [{a.source_kind}] {a.name} — {a.detail}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn btn-primary"
            style={{ justifyContent: "center" }}
            disabled={loading || !selectedArtifactId}
            onClick={() => onLoadArtifact(selectedArtifactId)}
          >
            {loading ? "Loading Artifact..." : "Plot Artifact & Scorecard"}
          </button>
        </div>
      )}

      {mode === "mcp" && (
        <div className="card">
          <div className="card-header">
            <span
              className="card-title"
              style={{ display: "flex", alignItems: "center", gap: 6 }}
            >
              <Cpu size={14} color="#38bdf8" />
              Pyrite Native Rust MCP Server
            </span>
            <button
              type="button"
              className="btn btn-sm"
              title="Sync MCP-submitted runs & chart notes"
              onClick={onRefreshExternal}
            >
              <RefreshCw size={11} /> Sync
            </button>
          </div>
          <div style={{ fontSize: 11, color: "#94a3b8", lineHeight: 1.45 }}>
            Connect any LLM (Antigravity, Claude, opencode, local models) to read IS-blinded vaults, author DSL rules, train external ML models and push results via <code>submit_external_experiment</code>, investigate drawdown news, and pin notes onto your chart.
          </div>

          {mcpInfo && (
            <>
              <div className="param-row">
                <div className="param-head">
                  <span>Streamable HTTP Endpoint</span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => copyText("http", mcpInfo.http_endpoint)}
                  >
                    {copiedKey === "http" ? <Check size={10} /> : <Copy size={10} />}
                    Copy
                  </button>
                </div>
                <div
                  className="mono"
                  style={{
                    padding: "5px 7px",
                    borderRadius: 5,
                    background: "#0b1120",
                    border: "1px solid #1e293b",
                    fontSize: 11,
                    color: "#38bdf8",
                  }}
                >
                  {mcpInfo.http_endpoint}
                </div>
              </div>

              <div className="param-row">
                <div className="param-head">
                  <span>Stdio MCP Client Config</span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => copyText("stdio", stdioConfigSnippet)}
                  >
                    {copiedKey === "stdio" ? <Check size={10} /> : <Copy size={10} />}
                    Copy JSON
                  </button>
                </div>
                <pre
                  className="mono"
                  style={{
                    margin: 0,
                    padding: 7,
                    borderRadius: 5,
                    background: "#0b1120",
                    border: "1px solid #1e293b",
                    fontSize: 10,
                    color: "#cbd5e1",
                    overflowX: "auto",
                  }}
                >
                  {stdioConfigSnippet}
                </pre>
              </div>

              <div style={{ fontSize: 10, color: "#94a3b8" }}>
                <strong>{mcpInfo.tool_count} Exposed Tools:</strong>{" "}
                <span className="mono">{mcpInfo.tools.join(", ")}</span>
              </div>
            </>
          )}
        </div>
      )}

      {/* Scorecard */}
      {activeResult && sc && (
        <>
          <div
            className={`verdict-banner ${
              sc.verdict === "SURVIVED_IS_GATES" ? "verdict-pass" : "verdict-fail"
            }`}
          >
            <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
              {sc.verdict === "SURVIVED_IS_GATES" ? (
                <ShieldCheck size={16} />
              ) : (
                <ShieldAlert size={16} />
              )}
              {sc.verdict} ({sc.passed_gates}/{sc.total_gates})
            </span>
            <button
              type="button"
              className="btn btn-sm"
              title="Clear Overlay"
              onClick={onClearResult}
            >
              <X size={12} />
            </button>
          </div>

          <div className="card">
            <div className="card-title">{activeResult.title}</div>
            <div className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
              IS &lt;= {activeResult.is_cutoff} · n_obs={sc.n_obs} · ann={sc.periods_per_year}
              {activeResult.hypothesis_id ? ` · hyp=${activeResult.hypothesis_id}` : ""}
            </div>

            {activeResult.canary_audit && (
              <div
                style={{
                  padding: "5px 7px",
                  borderRadius: 5,
                  fontSize: 10,
                  background: activeResult.canary_audit.passed
                    ? "rgba(16, 185, 129, 0.1)"
                    : "rgba(239, 68, 68, 0.1)",
                  border: activeResult.canary_audit.passed
                    ? "1px solid rgba(16, 185, 129, 0.35)"
                    : "1px solid rgba(239, 68, 68, 0.35)",
                  color: activeResult.canary_audit.passed ? "#34d399" : "#fca5a5",
                }}
              >
                <strong className="mono">
                  CANARY [{activeResult.canary_audit.status}]
                </strong>{" "}
                — {activeResult.canary_audit.detail}
              </div>
            )}

            <div className="metrics-grid">
              <div className="metric-box">
                <div className="metric-label">Ann. Sharpe</div>
                <div
                  className="metric-val"
                  style={{ color: sc.sr_annualized >= 0.5 ? "#10b981" : "#f59e0b" }}
                >
                  {sc.sr_annualized >= 0 ? "+" : ""}
                  {sc.sr_annualized.toFixed(4)}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">2x Fric Sharpe</div>
                <div
                  className="metric-val"
                  style={{
                    color: sc.min_2x_friction_sharpe_ann >= 0.5 ? "#10b981" : "#ef4444",
                  }}
                >
                  {sc.min_2x_friction_sharpe_ann >= 0 ? "+" : ""}
                  {sc.min_2x_friction_sharpe_ann.toFixed(4)}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">DSR (N={sc.dsr_n_trials})</div>
                <div
                  className="metric-val"
                  style={{ color: sc.dsr >= 0.95 ? "#10b981" : "#ef4444" }}
                >
                  {sc.dsr.toFixed(4)}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">CSCV PBO</div>
                <div
                  className="metric-val"
                  style={{ color: sc.pbo <= 0.25 ? "#10b981" : "#ef4444" }}
                >
                  {sc.pbo.toFixed(4)}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Total Return</div>
                <div
                  className="metric-val"
                  style={{ color: sc.total_return >= 0 ? "#10b981" : "#ef4444" }}
                >
                  {(sc.total_return * 100).toFixed(2)}%
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Max Drawdown</div>
                <div
                  className="metric-val"
                  style={{ color: sc.max_drawdown <= 0.25 ? "#f59e0b" : "#ef4444" }}
                >
                  -{(sc.max_drawdown * 100).toFixed(2)}%
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Regime Conc.</div>
                <div className="metric-val">
                  {sc.max_regime_concentration.toFixed(4)}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Trades / Skew</div>
                <div className="metric-val">
                  {sc.trade_count} · {sc.skew.toFixed(2)}
                </div>
              </div>
            </div>
          </div>

          {/* Kill Gate Pass/Fail Checklist */}
          <div className="card">
            <div className="card-title">Kill-Gate Audit</div>
            {sc.gates.map((g) => (
              <div key={g.gate_id} className="gate-row">
                <div>
                  <div style={{ fontWeight: 600, color: "#e2e8f0" }}>{g.label}</div>
                  <div className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
                    {g.detail}
                  </div>
                </div>
                <span className={g.passed ? "badge-pass" : "badge-fail"}>
                  {g.passed ? "PASS" : "KILL"}
                </span>
              </div>
            ))}
          </div>

          {/* Walk-Forward Folds */}
          {activeResult.walk_forward_folds.length > 0 && (
            <div className="card">
              <div className="card-title">Causal Walk-Forward Folds</div>
              <table className="mini-table">
                <thead>
                  <tr>
                    <th>Fold</th>
                    <th>Window</th>
                    <th>SR</th>
                    <th>Ret</th>
                    <th>DD</th>
                  </tr>
                </thead>
                <tbody>
                  {activeResult.walk_forward_folds.map((f) => (
                    <tr key={f.fold_index}>
                      <td style={{ color: f.passed ? "#10b981" : "#ef4444" }}>
                        WF-{f.fold_index}
                      </td>
                      <td style={{ color: "#94a3b8" }}>
                        {f.test_start_date.slice(0, 7)}
                      </td>
                      <td style={{ color: f.passed ? "#10b981" : "#ef4444" }}>
                        {f.test_sharpe_ann >= 0 ? "+" : ""}
                        {f.test_sharpe_ann.toFixed(2)}
                      </td>
                      <td>{(f.test_return * 100).toFixed(1)}%</td>
                      <td>-{(f.test_max_drawdown * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* 4-Block Regime Breakdown */}
          {activeResult.regime_blocks.length > 0 && (
            <div className="card">
              <div className="card-title">4-Block Regime Breakdown</div>
              {activeResult.regime_blocks.map((b) => (
                <div
                  key={b.block_index}
                  style={{ display: "flex", flexDirection: "column", gap: 3 }}
                >
                  <div className="param-head mono">
                    <span>
                      B{b.block_index} ({b.start_date.slice(0, 4)}..{b.end_date.slice(0, 4)})
                    </span>
                    <span>
                      SR {b.sharpe_ann >= 0 ? "+" : ""}
                      {b.sharpe_ann.toFixed(2)} · {(b.positive_share * 100).toFixed(0)}% share
                    </span>
                  </div>
                  <div
                    style={{
                      height: 6,
                      borderRadius: 3,
                      background: "#1f2937",
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        width: `${Math.min(100, Math.max(2, b.positive_share * 100))}%`,
                        height: "100%",
                        background:
                          b.positive_share > 0.6
                            ? "#ef4444"
                            : b.sharpe_ann >= 0
                              ? "#10b981"
                              : "#64748b",
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}

      {/* Severe-Drop Investigator (works on active run drawdowns AND any IS date!) */}
      <DropInvestigator
        vaultId={vaultId}
        symbol={symbol}
        timeframe={timeframe}
        events={activeResult?.drawdown_events ?? []}
        onNotePinned={onRefreshExternal}
      />

      {/* Recent SQLite cached runs — clickable to load & plot (including MCP external models!) */}
      {recentRuns.length > 0 && (
        <div className="card">
          <div className="card-header">
            <span className="card-title">Recent Runs (Click to Plot)</span>
            <button
              type="button"
              className="btn btn-sm"
              title="Refresh runs & MCP notes"
              onClick={onRefreshExternal}
            >
              <RefreshCw size={10} />
            </button>
          </div>
          <table className="mini-table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th>SR</th>
                <th>DSR</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {recentRuns.slice(0, 8).map((r) => (
                <tr
                  key={r.run_id}
                  style={{ cursor: "pointer" }}
                  title={`Click to load ${r.run_id} (${r.symbol} ${r.timeframe}) onto chart`}
                  onClick={() => onLoadStoredRun(r.run_id)}
                >
                  <td
                    style={{
                      maxWidth: 130,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      color: "#38bdf8",
                    }}
                  >
                    {r.strategy_id.slice(0, 20)}
                  </td>
                  <td>{r.sharpe_ann.toFixed(2)}</td>
                  <td>{r.dsr.toFixed(2)}</td>
                  <td
                    style={{
                      color:
                        r.verdict === "SURVIVED_IS_GATES" ? "#10b981" : "#ef4444",
                    }}
                  >
                    {r.verdict === "SURVIVED_IS_GATES" ? "PASS" : "KILL"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
