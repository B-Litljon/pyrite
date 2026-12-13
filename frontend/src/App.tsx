/**
 * Root workbench shell and state coordinator for the Pyrite Strategy Falsification Lab.
 *
 * Plain English:
 * Connects every panel of the Pyrite UI into a single three-column research
 * workspace: the top bar (blinded vault, symbol, Polars timeframe resampler,
 * and hard In-Sample cutoff shield), the causal WebSocket replay transport bar,
 * the left drawing tool rail, the center multi-pane chart canvas, and the
 * right-hand tabbed drawer for statistical strategy falsification and stacked
 * technical indicators.
 *
 * Mechanism:
 * - Hydrates all catalogs (vaults, Rust/TA-Lib indicators, native strategies,
 *   custom SQLite DSL strategies, legacy artifacts, hypotheses, MCP metadata)
 *   and the last saved SQLite workspace layout in parallel on mount.
 * - Debounces SQLite layout persistence (`350ms`) and Rust indicator computation
 *   (`90ms`) while gating layout writes behind `layoutHydratedRef` so initial
 *   empty state never overwrites the user's saved session.
 * - Manages the `/api/ws/replay` WebSocket connection when Causal Replay is
 *   toggled on: switches `ChartCanvas` from full IS `bars`/`indicatorOutputs`
 *   to streamed `replayBars`/`replayIndicators` so zero future candles exist
 *   in browser memory beyond the replay cursor.
 */
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Shield, Layers, FlaskConical } from "lucide-react";
import { api, replayWsUrl } from "./api";
import { ChartCanvas } from "./components/ChartCanvas";
import { DrawingToolbar } from "./components/DrawingToolbar";
import { FalsificationPanel } from "./components/FalsificationPanel";
import { IndicatorDrawer } from "./components/IndicatorDrawer";
import { ReplayControls } from "./components/ReplayControls";
import type {
  ActiveIndicatorConfig,
  ArtifactCatalogEntry,
  CustomStrategyRecord,
  DrawingRecord,
  DrawingToolType,
  DslStrategySpec,
  FalsificationResultView,
  HealthResponse,
  HypothesisRecord,
  IndicatorCatalogEntry,
  IndicatorOutput,
  McpInfo,
  OhlcvBar,
  ReplayServerMsg,
  StrategyRunSummary,
  StrategySpecMeta,
  Timeframe,
  VaultMetadata,
} from "./types";

/** Ordered Polars resampling intervals displayed in the top timeframe button group. */
const ALL_TIMEFRAMES: Timeframe[] = ["5m", "15m", "1h", "4h", "1d", "1w", "1mo"];

/**
 * Top-level Pyrite application component managing workspace scope, indicator
 * stacking, SQLite persistence, falsification execution, and WebSocket replay.
 */
export const App: React.FC = () => {
  // Backend catalogs & server metadata loaded during bootstrap
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [vaults, setVaults] = useState<VaultMetadata[]>([]);
  const [indicatorCatalog, setIndicatorCatalog] = useState<IndicatorCatalogEntry[]>([]);
  const [strategies, setStrategies] = useState<StrategySpecMeta[]>([]);
  const [customStrategies, setCustomStrategies] = useState<CustomStrategyRecord[]>([]);
  const [dslPresets, setDslPresets] = useState<DslStrategySpec[]>([]);
  const [hypotheses, setHypotheses] = useState<HypothesisRecord[]>([]);
  const [mcpInfo, setMcpInfo] = useState<McpInfo | null>(null);
  const [artifacts, setArtifacts] = useState<ArtifactCatalogEntry[]>([]);
  const [recentRuns, setRecentRuns] = useState<StrategyRunSummary[]>([]);

  // Active data scope: blinded vault, ticker symbol (+ search filter), and bar timeframe
  const [vaultId, setVaultId] = useState<string>("");
  const [symbol, setSymbol] = useState<string>("");
  const [symbolFilter, setSymbolFilter] = useState<string>("");
  const [timeframe, setTimeframe] = useState<Timeframe>("1d");

  // Full In-Sample OHLCV bars and computed Rust/TA-Lib indicator series
  const [bars, setBars] = useState<OhlcvBar[]>([]);
  const [isCutoff, setIsCutoff] = useState<string>("");
  const [activeIndicators, setActiveIndicators] = useState<ActiveIndicatorConfig[]>([]);
  const [indicatorOutputs, setIndicatorOutputs] = useState<IndicatorOutput[]>([]);

  // SQLite-persisted chart drawings and active vector tool selection
  const [drawings, setDrawings] = useState<DrawingRecord[]>([]);
  const [activeTool, setActiveTool] = useState<DrawingToolType>("cursor");
  const [drawColor, setDrawColor] = useState<string>("#f59e0b");
  const [selectedDrawingId, setSelectedDrawingId] = useState<string | null>(null);

  // Right-hand drawer tab and active falsification run / scorecard overlay state
  const [drawerTab, setDrawerTab] = useState<"falsification" | "indicators">("falsification");
  const [falsification, setFalsification] = useState<FalsificationResultView | null>(null);
  const [falsLoading, setFalsLoading] = useState(false);
  const [falsError, setFalsError] = useState<string | null>(null);
  const [globalError, setGlobalError] = useState<string | null>(null);

  // Causal WebSocket replay state (streams bars 1-by-1 from Rust with zero future leakage)
  const [replayActive, setReplayActive] = useState(false);
  const [replayConnected, setReplayConnected] = useState(false);
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [replaySpeed, setReplaySpeed] = useState(1);
  const [replayCursor, setReplayCursor] = useState(0);
  const [replayTotal, setReplayTotal] = useState(0);
  const [replayBars, setReplayBars] = useState<OhlcvBar[]>([]);
  const [replayIndicators, setReplayIndicators] = useState<IndicatorOutput[]>([]);
  const wsRef = useRef<WebSocket | null>(null);
  // Guards the debounced layout-save effect so pre-hydration defaults never clobber SQLite
  const layoutHydratedRef = useRef(false);

  // Lookup descriptor for the currently selected blinded vault
  const currentVault = useMemo(
    () => vaults.find((v) => v.dataset_id === vaultId) || null,
    [vaults, vaultId],
  );

  // Case-insensitive symbol list filtered by ticker or GICS/asset sector name
  const filteredSymbols = useMemo(() => {
    if (!currentVault) return [];
    const q = symbolFilter.trim().toLowerCase();
    if (!q) return currentVault.symbols;
    return currentVault.symbols.filter((s) => {
      const sec = currentVault.symbol_sectors[s] || "";
      return s.toLowerCase().includes(q) || sec.toLowerCase().includes(q);
    });
  }, [currentVault, symbolFilter]);

  // Bootstrap metadata & saved layout concurrently on initial mount (`[]`)
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        // Optional endpoints (.catch) degrade gracefully so core charting still boots
        const [h, vList, indCat, stratCat, artList, savedLayout, customData, mcp, hyps] =
          await Promise.all([
            api.health(),
            api.listVaults(),
            api.indicatorCatalog(),
            api.strategyCatalog(),
            api.listArtifacts(),
            api.getLayout().catch(() => null),
            api.listCustomStrategies().catch(() => ({ saved: [], presets: [] })),
            api.getMcpInfo().catch(() => null),
            api.listHypotheses().catch(() => []),
          ]);
        if (!alive) return;
        setHealth(h);
        setVaults(vList);
        setIndicatorCatalog(indCat);
        setStrategies(stratCat);
        setArtifacts(artList);
        setCustomStrategies(customData.saved);
        setDslPresets(customData.presets);
        setMcpInfo(mcp);
        setHypotheses(hyps);

        const defaultVault =
          (savedLayout &&
            typeof savedLayout.vault_id === "string" &&
            vList.find((v) => v.dataset_id === savedLayout.vault_id)) ||
          vList[0];

        if (defaultVault) {
          setVaultId(defaultVault.dataset_id);
          const savedSym =
            savedLayout &&
            typeof savedLayout.symbol === "string" &&
            defaultVault.symbols.includes(savedLayout.symbol)
              ? savedLayout.symbol
              : defaultVault.symbols[0] || "";
          setSymbol(savedSym);
          const savedTf =
            savedLayout &&
            typeof savedLayout.timeframe === "string" &&
            defaultVault.supported_timeframes.includes(savedLayout.timeframe as Timeframe)
              ? (savedLayout.timeframe as Timeframe)
              : defaultVault.native_timeframe;
          setTimeframe(savedTf);
          setIsCutoff(defaultVault.is_cutoff);
        }

        if (savedLayout && Array.isArray(savedLayout.indicators)) {
          setActiveIndicators(savedLayout.indicators as ActiveIndicatorConfig[]);
        } else if (indCat.length >= 2) {
          // Helpful starter stack: EMA Ribbon + RSI
          const ema = indCat.find((i) => i.id === "ema_ribbon");
          const rsi = indCat.find((i) => i.id === "rsi");
          const initStack: ActiveIndicatorConfig[] = [];
          for (const entry of [ema, rsi]) {
            if (!entry) continue;
            const defaults: Record<string, unknown> = {};
            for (const ps of entry.param_schema) defaults[ps.key] = ps.default_value;
            initStack.push({
              instance_id: `${entry.id}_1`,
              indicator_id: entry.id,
              params: defaults,
              visible: true,
            });
          }
          setActiveIndicators(initStack);
        }
        // Mark hydration complete so subsequent user changes persist to SQLite
        layoutHydratedRef.current = true;
      } catch (e) {
        if (alive) setGlobalError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      alive = false;
    };
  }, []);

  // Persist workspace layout & stacked indicators to SQLite
  useEffect(() => {
    if (!layoutHydratedRef.current || !vaultId || !symbol) return;
    const timer = window.setTimeout(() => {
      api
        .saveLayout({
          vault_id: vaultId,
          symbol,
          timeframe,
          indicators: activeIndicators,
        })
        .catch(() => {});
    }, 350);
    return () => window.clearTimeout(timer);
  }, [vaultId, symbol, timeframe, activeIndicators]);

  // Load IS-blinded OHLCV bars + persisted SQLite drawings + recent runs on scope change
  useEffect(() => {
    if (!vaultId || !symbol) return;
    let alive = true;
    setGlobalError(null);
    Promise.all([
      api.getBars(vaultId, symbol, timeframe),
      api.listDrawings(vaultId, symbol, timeframe),
      api.listRuns(vaultId),
    ])
      .then(([barRes, drwList, runList]) => {
        if (!alive) return;
        setBars(barRes.bars);
        setIsCutoff(barRes.is_cutoff);
        setDrawings(drwList);
        setRecentRuns(runList);
        setSelectedDrawingId(null);
      })
      .catch((e) => {
        if (alive) setGlobalError(e instanceof Error ? e.message : String(e));
      });
    return () => {
      alive = false;
    };
  }, [vaultId, symbol, timeframe]);

  // Compute stacked Rust indicators (debounced 90ms) when not in replay mode
  useEffect(() => {
    if (replayActive || !vaultId || !symbol) return;
    if (activeIndicators.filter((i) => i.visible).length === 0) {
      setIndicatorOutputs([]);
      return;
    }
    let alive = true;
    const timer = window.setTimeout(() => {
      api
        .computeIndicators(vaultId, symbol, timeframe, activeIndicators)
        .then((outs) => {
          if (alive) setIndicatorOutputs(outs);
        })
        .catch(() => {});
    }, 90);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [vaultId, symbol, timeframe, activeIndicators, replayActive]);

  // Keyboard shortcuts (Escape cancels drawing tool, Delete removes selected drawing)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setActiveTool("cursor");
        setSelectedDrawingId(null);
      }
      if ((e.key === "Delete" || e.key === "Backspace") && selectedDrawingId) {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
        handleDeleteSelectedDrawing();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  // WebSocket Causal Replay lifecycle
  useEffect(() => {
    if (!replayActive || !vaultId || !symbol) {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      setReplayConnected(false);
      setReplayPlaying(false);
      return;
    }

    const ws = new WebSocket(replayWsUrl());
    wsRef.current = ws;

    ws.onopen = () => {
      setReplayConnected(true);
      // Seed the causal replay cursor ~20% into the IS history (clamped 20..120 bars)
      // so lookback indicators have immediate warmup context on initial render.
      ws.send(
        JSON.stringify({
          type: "init",
          vault_id: vaultId,
          symbol,
          timeframe,
          start_index: Math.min(120, Math.max(20, Math.floor(bars.length * 0.2))),
          indicators: activeIndicators
            .filter((i) => i.visible)
            .map((i) => ({
              instance_id: i.instance_id,
              indicator_id: i.indicator_id,
              params: i.params,
            })),
        }),
      );
    };

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as ReplayServerMsg;
        if (msg.type === "snapshot") {
          // Full prefix snapshot (bars 0..=cursor) sent on init, seek, or indicator update
          setReplayBars(msg.bars);
          setReplayIndicators(msg.indicators);
          setReplayCursor(msg.cursor);
          setReplayTotal(msg.total_bars);
          setReplayPlaying(msg.playing);
          setReplaySpeed(msg.speed);
          setIsCutoff(msg.is_cutoff);
        } else if (msg.type === "bar_tick") {
          // Single newly revealed causal bar + incremental indicator tail points
          setReplayBars((prev) => [...prev, msg.bar]);
          setReplayIndicators((prev) => {
            if (prev.length === 0) return msg.indicators;
            return prev.map((existing) => {
              const inc = msg.indicators.find(
                (i) => i.instance_id === existing.instance_id,
              );
              if (!inc) return existing;
              return {
                ...existing,
                series: existing.series.map((s) => {
                  const incSer = inc.series.find((x) => x.id === s.id);
                  if (!incSer || incSer.points.length === 0) return s;
                  return {
                    ...s,
                    points: [...s.points, ...incSer.points],
                  };
                }),
              };
            });
          });
          setReplayCursor(msg.cursor);
          setReplayTotal(msg.total_bars);
          setReplayPlaying(msg.playing);
          setReplaySpeed(msg.speed);
        } else if (msg.type === "status") {
          setReplayCursor(msg.cursor);
          setReplayTotal(msg.total_bars);
          setReplayPlaying(msg.playing);
          setReplaySpeed(msg.speed);
        } else if (msg.type === "error") {
          setGlobalError(msg.message);
        }
      } catch {
        // ignore malformed frame
      }
    };

    ws.onclose = () => {
      setReplayConnected(false);
      setReplayPlaying(false);
    };

    return () => {
      ws.close();
      wsRef.current = null;
    };
  }, [replayActive, vaultId, symbol, timeframe]);

  // Push indicator updates into live WS replay session
  useEffect(() => {
    if (!replayActive || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
    wsRef.current.send(
      JSON.stringify({
        type: "update_indicators",
        indicators: activeIndicators
          .filter((i) => i.visible)
          .map((i) => ({
            instance_id: i.instance_id,
            indicator_id: i.indicator_id,
            params: i.params,
          })),
      }),
    );
  }, [activeIndicators, replayActive]);

  /**
   * Sends a JSON control command (`play`, `pause`, `step`, `set_speed`,
   * `seek_date`, `seek_index`) over the active causal replay WebSocket.
   */
  const sendReplayCmd = useCallback((cmd: Record<string, unknown>) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(cmd));
    }
  }, []);

  /**
   * Switches the active blinded vault, exits any running replay session, resets
   * the symbol filter, selects the vault's first symbol, and falls back to the
   * vault's `native_timeframe` if the previous timeframe is unsupported.
   */
  const handleVaultChange = (newVaultId: string) => {
    setReplayActive(false);
    setVaultId(newVaultId);
    setSymbolFilter("");
    const v = vaults.find((x) => x.dataset_id === newVaultId);
    if (v) {
      setSymbol(v.symbols[0] || "");
      if (!v.supported_timeframes.includes(timeframe)) {
        setTimeframe(v.native_timeframe);
      }
      setIsCutoff(v.is_cutoff);
    }
  };

  /**
   * Optimistically appends a newly drawn vector annotation to local state and
   * persists it asynchronously to SQLite via `POST /api/drawings`.
   */
  const handleCreateDrawing = (drawing: DrawingRecord) => {
    setDrawings((prev) => [...prev, drawing]);
    api.upsertDrawing(drawing).catch((e) => {
      setGlobalError(e instanceof Error ? e.message : String(e));
    });
  };

  /**
   * Removes the currently selected drawing from local state and deletes its
   * record from SQLite (`DELETE /api/drawings/:id`).
   */
  const handleDeleteSelectedDrawing = () => {
    if (!selectedDrawingId) return;
    const target = selectedDrawingId;
    setDrawings((prev) => prev.filter((d) => d.id !== target));
    setSelectedDrawingId(null);
    api.deleteDrawing(target).catch(() => {});
  };

  /**
   * Clears all drawings for the current `(vaultId, symbol, timeframe)` scope
   * both locally and in SQLite.
   */
  const handleClearDrawings = () => {
    setDrawings([]);
    setSelectedDrawingId(null);
    api.clearDrawings(vaultId, symbol, timeframe).catch(() => {});
  };

  /**
   * Stacks a new indicator instance onto the workspace initialized with its
   * catalog default parameters and a unique timestamp-suffixed `instance_id`.
   */
  const handleAddIndicator = (entry: IndicatorCatalogEntry) => {
    const defaults: Record<string, unknown> = {};
    for (const ps of entry.param_schema) defaults[ps.key] = ps.default_value;
    const inst: ActiveIndicatorConfig = {
      instance_id: `${entry.id}_${Date.now().toString(36).slice(-4)}`,
      indicator_id: entry.id,
      params: defaults,
      visible: true,
    };
    setActiveIndicators((prev) => [...prev, inst]);
  };

  /**
   * Updates a single hyperparameter on an active indicator instance, triggering
   * a debounced Rust recomputation (or live WebSocket `update_indicators` push).
   */
  const handleUpdateIndicatorParam = (
    instanceId: string,
    key: string,
    value: unknown,
  ) => {
    setActiveIndicators((prev) =>
      prev.map((i) =>
        i.instance_id === instanceId
          ? { ...i, params: { ...i.params, [key]: value } }
          : i,
      ),
    );
  };

  /**
   * Toggles visibility of a stacked indicator without discarding its tuned parameters.
   */
  const handleToggleIndicatorVisible = (instanceId: string) => {
    setActiveIndicators((prev) =>
      prev.map((i) =>
        i.instance_id === instanceId ? { ...i, visible: !i.visible } : i,
      ),
    );
  };

  /**
   * Permanently removes a stacked indicator instance from the active workspace.
   */
  const handleRemoveIndicator = (instanceId: string) => {
    setActiveIndicators((prev) => prev.filter((i) => i.instance_id !== instanceId));
  };

  /**
   * Runs a compiled pure-Rust strategy against the active `(vaultId, symbol, timeframe)`
   * In-Sample series, plots the resulting scorecard/overlays, and refreshes both
   * recent SQLite runs and hypothesis trial-budget counters.
   */
  const handleRunStrategy = async (payload: {
    strategy_id: string;
    params: Record<string, unknown>;
    slippage_bps: number;
    commission_bps: number;
    n_folds: number;
    hypothesis_id?: string;
  }) => {
    setFalsLoading(true);
    setFalsError(null);
    try {
      const res = await api.runFalsification({
        vault_id: vaultId,
        symbol,
        timeframe,
        ...payload,
      });
      setFalsification(res);
      api.listRuns(vaultId).then(setRecentRuns).catch(() => {});
      api.listHypotheses().then(setHypotheses).catch(() => {});
    } catch (e) {
      setFalsError(e instanceof Error ? e.message : String(e));
    } finally {
      setFalsLoading(false);
    }
  };

  /**
   * Pre-registers a new economic hypothesis with a trial budget cap in SQLite
   * scoped to the active `(vaultId, symbol, timeframe)`.
   */
  const handleOpenHypothesis = async (payload: {
    title: string;
    thesis: string;
    trial_budget: number;
  }) => {
    setFalsError(null);
    try {
      await api.openHypothesis({
        ...payload,
        vault_id: vaultId,
        symbol,
        timeframe,
      });
      const hyps = await api.listHypotheses();
      setHypotheses(hyps);
    } catch (e) {
      setFalsError(e instanceof Error ? e.message : String(e));
    }
  };

  /**
   * Loads a read-only legacy `build-A-bot` artifact from `experiments/`, switches
   * the chart scope to match the artifact's vault and symbol when available, and
   * overlays its equity curve, trade markers, and scorecard.
   */
  const handleLoadArtifact = async (artifactId: string) => {
    setFalsLoading(true);
    setFalsError(null);
    try {
      const res = await api.loadArtifact(artifactId);
      setFalsification(res);
      if (res.vault_id && vaults.some((v) => v.dataset_id === res.vault_id)) {
        const targetVault = vaults.find((v) => v.dataset_id === res.vault_id)!;
        setVaultId(targetVault.dataset_id);
        if (res.symbol && targetVault.symbols.includes(res.symbol)) {
          setSymbol(res.symbol);
        } else if (targetVault.symbols.length > 0) {
          setSymbol(targetVault.symbols[0]);
        }
      }
    } catch (e) {
      setFalsError(e instanceof Error ? e.message : String(e));
    } finally {
      setFalsLoading(false);
    }
  };

  /**
   * Re-fetches strategies, hypotheses, custom DSL definitions, recent runs, and
   * chart drawings from SQLite—used after DSL mutations, pinned drop notes, or
   * external LLM agent actions submitted through Pyrite's MCP server.
   */
  const refreshStrategiesAndExternal = useCallback(() => {
    api.strategyCatalog().then(setStrategies).catch(() => {});
    api.listHypotheses().then(setHypotheses).catch(() => {});
    api
      .listCustomStrategies()
      .then((d) => {
        setCustomStrategies(d.saved);
        setDslPresets(d.presets);
      })
      .catch(() => {});
    if (vaultId) {
      api.listRuns(vaultId).then(setRecentRuns).catch(() => {});
      if (symbol) {
        api.listDrawings(vaultId, symbol, timeframe).then(setDrawings).catch(() => {});
      }
    }
  }, [vaultId, symbol, timeframe]);

  /**
   * Persists a custom `DslStrategySpec` from `StrategyBuilder` into SQLite.
   */
  const handleSaveCustomStrategy = async (spec: DslStrategySpec) => {
    setFalsError(null);
    try {
      await api.saveCustomStrategy(spec);
      refreshStrategiesAndExternal();
    } catch (e) {
      setFalsError(e instanceof Error ? e.message : String(e));
    }
  };

  /**
   * Deletes a saved custom DSL strategy from SQLite and refreshes the builder list.
   */
  const handleDeleteCustomStrategy = async (id: string) => {
    setFalsError(null);
    try {
      await api.deleteCustomStrategy(id);
      refreshStrategiesAndExternal();
    } catch (e) {
      setFalsError(e instanceof Error ? e.message : String(e));
    }
  };

  /**
   * Runs a custom `DslStrategySpec` through the Rust causal DSL backtester and
   * 4-fold walk-forward kill-gate engine, optionally saving it to SQLite first.
   */
  const handleRunCustomStrategy = async (spec: DslStrategySpec, save: boolean) => {
    setFalsLoading(true);
    setFalsError(null);
    try {
      const res = await api.runCustomStrategy({
        vault_id: vaultId,
        symbol,
        timeframe,
        spec,
        save,
        n_folds: 4,
      });
      setFalsification(res);
      refreshStrategiesAndExternal();
    } catch (e) {
      setFalsError(e instanceof Error ? e.message : String(e));
    } finally {
      setFalsLoading(false);
    }
  };

  /**
   * Reloads a cached native, DSL, or MCP-submitted external ML run from SQLite
   * by `runId` and aligns the active chart vault/symbol to the stored experiment.
   */
  const handleLoadStoredRun = async (runId: string) => {
    setFalsLoading(true);
    setFalsError(null);
    try {
      const res = await api.getExperiment(runId);
      setFalsification(res);
      if (res.vault_id && vaults.some((v) => v.dataset_id === res.vault_id)) {
        const targetVault = vaults.find((v) => v.dataset_id === res.vault_id)!;
        setVaultId(targetVault.dataset_id);
        if (res.symbol && targetVault.symbols.includes(res.symbol)) {
          setSymbol(res.symbol);
        }
      }
    } catch (e) {
      setFalsError(e instanceof Error ? e.message : String(e));
    } finally {
      setFalsLoading(false);
    }
  };

  // Switch data sources routed to ChartCanvas based on whether Causal WS Replay is active
  const displayBars = replayActive ? replayBars : bars;
  const displayIndicators = replayActive ? replayIndicators : indicatorOutputs;
  const currentReplayDate =
    replayBars.length > 0 ? replayBars[replayBars.length - 1].date_str : "";

  return (
    <div className="app-shell">
      {/* Top Workbench Header */}
      <header className="topbar">
        <div className="brand">
          <img
            src="/favicon-64x64.png"
            alt="Pyrite"
            width={24}
            height={24}
            style={{ borderRadius: 5, display: "block", flexShrink: 0 }}
          />
          <span>PYRITE</span>
          <span className="brand-sub">FALSIFICATION LAB</span>
        </div>

        <select
          className="select-input"
          value={vaultId}
          onChange={(e) => handleVaultChange(e.target.value)}
          title="Blinded Vault Selector"
        >
          {vaults.map((v) => (
            <option key={v.dataset_id} value={v.dataset_id}>
              {v.dataset_id} ({v.n_symbols} syms)
            </option>
          ))}
        </select>

        {currentVault && currentVault.n_symbols > 25 && (
          <input
            type="text"
            className="text-input"
            style={{ width: 110 }}
            placeholder="Filter sym..."
            value={symbolFilter}
            onChange={(e) => setSymbolFilter(e.target.value)}
          />
        )}

        <select
          className="select-input mono"
          value={symbol}
          onChange={(e) => {
            setReplayActive(false);
            setSymbol(e.target.value);
          }}
          title="Symbol Selector"
        >
          {filteredSymbols.map((s) => {
            const sec = currentVault?.symbol_sectors[s];
            return (
              <option key={s} value={s}>
                {s}
                {sec ? ` [${sec}]` : ""}
              </option>
            );
          })}
        </select>

        <div className="tf-group" title="Polars Timeframe Resampler">
          {ALL_TIMEFRAMES.map((tf) => {
            const supported = currentVault
              ? currentVault.supported_timeframes.includes(tf)
              : tf === "1d";
            return (
              <button
                key={tf}
                type="button"
                className={`tf-btn ${timeframe === tf ? "active" : ""}`}
                disabled={!supported}
                onClick={() => {
                  setReplayActive(false);
                  setTimeframe(tf);
                }}
              >
                {tf.toUpperCase()}
              </button>
            );
          })}
        </div>

        {/* Always-Visible Hard IS Cutoff Badge */}
        <div
          className="is-cutoff-badge"
          title={`Hard In-Sample ceiling enforced in pyrite-core. OOS-1 & OOS-2 are blocked by default. Audit log overrides: ${health?.oos_audit_entries ?? 0}`}
        >
          <Shield size={13} />
          <span>IS CUTOFF: {isCutoff || "LOADING"}</span>
          <span style={{ opacity: 0.7 }}>· OOS LOCKED</span>
        </div>

        <div className="topbar-spacer" />

        {health && (
          <span className="mono" style={{ fontSize: 10, color: "#64748b" }}>
            RUST · {health.vault_count} VAULTS · OOS AUDITS: {health.oos_audit_entries}
          </span>
        )}
      </header>

      {/* Causal WebSocket Replay Bar */}
      <ReplayControls
        active={replayActive}
        connected={replayConnected}
        playing={replayPlaying}
        speed={replaySpeed}
        cursor={replayCursor}
        totalBars={replayTotal}
        currentDate={currentReplayDate}
        isCutoff={isCutoff}
        onToggleReplay={() => setReplayActive((v) => !v)}
        onPlay={() => sendReplayCmd({ type: "play" })}
        onPause={() => sendReplayCmd({ type: "pause" })}
        onStep={() => sendReplayCmd({ type: "step" })}
        onSetSpeed={(sp) => sendReplayCmd({ type: "set_speed", speed: sp })}
        onSeekDate={(date) => sendReplayCmd({ type: "seek_date", date })}
        onSeekIndex={(index) => sendReplayCmd({ type: "seek_index", index })}
      />

      {globalError && (
        <div style={{ padding: "6px 12px" }}>
          <div className="error-banner">{globalError}</div>
        </div>
      )}

      {/* Main 3-Column Workbench */}
      <div className="workspace-body">
        <DrawingToolbar
          activeTool={activeTool}
          onSelectTool={setActiveTool}
          drawColor={drawColor}
          onChangeColor={setDrawColor}
          selectedDrawingId={selectedDrawingId}
          onDeleteSelected={handleDeleteSelectedDrawing}
          drawingCount={drawings.length}
          onClearAll={handleClearDrawings}
        />

        <ChartCanvas
          vaultId={vaultId}
          symbol={symbol}
          timeframe={timeframe}
          bars={displayBars}
          indicators={displayIndicators}
          drawings={drawings}
          activeTool={activeTool}
          drawColor={drawColor}
          selectedDrawingId={selectedDrawingId}
          onSelectDrawing={setSelectedDrawingId}
          onCreateDrawing={handleCreateDrawing}
          onResetTool={() => setActiveTool("cursor")}
          falsification={falsification}
          replayMode={replayActive}
        />

        <aside className="right-drawer">
          <div className="drawer-tabs">
            <button
              type="button"
              className={`drawer-tab ${drawerTab === "falsification" ? "active" : ""}`}
              onClick={() => setDrawerTab("falsification")}
            >
              <FlaskConical size={14} />
              Falsification
            </button>
            <button
              type="button"
              className={`drawer-tab ${drawerTab === "indicators" ? "active" : ""}`}
              onClick={() => setDrawerTab("indicators")}
            >
              <Layers size={14} />
              Indicators ({activeIndicators.length})
            </button>
          </div>

          <div className="drawer-content">
            {drawerTab === "falsification" ? (
              <FalsificationPanel
                vaultId={vaultId}
                symbol={symbol}
                timeframe={timeframe}
                strategies={strategies}
                indicatorCatalog={indicatorCatalog}
                customStrategies={customStrategies}
                dslPresets={dslPresets}
                hypotheses={hypotheses}
                mcpInfo={mcpInfo}
                artifacts={artifacts}
                recentRuns={recentRuns}
                activeResult={falsification}
                loading={falsLoading}
                error={falsError}
                onRunStrategy={handleRunStrategy}
                onOpenHypothesis={handleOpenHypothesis}
                onSaveCustomStrategy={handleSaveCustomStrategy}
                onDeleteCustomStrategy={handleDeleteCustomStrategy}
                onRunCustomStrategy={handleRunCustomStrategy}
                onLoadArtifact={handleLoadArtifact}
                onLoadStoredRun={handleLoadStoredRun}
                onRefreshExternal={refreshStrategiesAndExternal}
                onClearResult={() => setFalsification(null)}
              />
            ) : (
              <IndicatorDrawer
                catalog={indicatorCatalog}
                activeIndicators={activeIndicators}
                onAdd={handleAddIndicator}
                onUpdateParam={handleUpdateIndicatorParam}
                onToggleVisible={handleToggleIndicatorVisible}
                onRemove={handleRemoveIndicator}
              />
            )}
          </div>
        </aside>
      </div>
    </div>
  );
};
