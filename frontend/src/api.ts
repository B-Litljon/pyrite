/**
 * HTTP REST and WebSocket client layer for the Pyrite Rust backend (`pyrite-server`).
 *
 * Plain English:
 * Centralizes every network request the React UI makes—loading blinded market
 * vaults and candles, computing Rust/TA-Lib technical indicators, running
 * falsification kill gates, saving custom DSL strategies and drawings to SQLite,
 * querying historical drop news, and deriving the causal replay WebSocket URL.
 *
 * Mechanism:
 * Uses relative `/api/...` endpoints so requests work seamlessly behind Vite's
 * dev proxy and when served directly from the compiled single-binary Axum HTTP
 * router. Heterogeneous run endpoints (`/api/falsification/run`,
 * `/api/custom-strategies/run`, `/api/experiments/:id`, `/api/artifacts/load`)
 * are normalized into a single `FalsificationResultView` shape so `ChartCanvas`
 * and `FalsificationPanel` can render all four strategy sources identically.
 */
import type {
  ActiveIndicatorConfig,
  ArtifactCatalogEntry,
  BarQueryResult,
  CustomStrategyRecord,
  DrawingRecord,
  DropInvestigationReport,
  DslStrategySpec,
  FalsificationResultView,
  HealthResponse,
  HypothesisRecord,
  IndicatorCatalogEntry,
  IndicatorOutput,
  McpInfo,
  StrategyRunSummary,
  StrategySpecMeta,
  VaultMetadata,
} from "./types";

/**
 * Executes a typed JSON `fetch` request against the Rust Axum server and unwraps
 * structured `{ error: string }` JSON error bodies on non-2xx responses.
 *
 * @param url - Relative `/api/...` path (with optional query string).
 * @param init - Optional standard `RequestInit` (HTTP method, headers, JSON body).
 * @returns Parsed JSON response cast to `T`.
 * @throws `Error` containing the backend's `body.error` detail or HTTP status text.
 */
async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.error) detail = body.error;
    } catch {
      // ignore non-JSON error bodies and fall back to status line
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

/**
 * Collection of typed REST API helpers mapping 1-to-1 onto `pyrite-server` Axum routes.
 */
export const api = {
  /**
   * `GET /api/health` — Fetches server status, discovered vault count, and OOS audit counter.
   * @returns `HealthResponse` summary object.
   */
  health: () => fetchJson<HealthResponse>("/api/health"),

  /**
   * `GET /api/vaults` — Lists all blinded market data vaults, their symbols, sectors, and IS cutoffs.
   * @returns Array of `VaultMetadata` descriptors.
   */
  listVaults: () => fetchJson<VaultMetadata[]>("/api/vaults"),

  /**
   * `GET /api/bars` — Loads Polars-resampled OHLCV bars for `(vaultId, symbol, timeframe)`,
   * strictly truncated at the vault's In-Sample cutoff ceiling.
   * @returns `BarQueryResult` containing `bars` and IS truncation metadata.
   */
  getBars: (vaultId: string, symbol: string, timeframe: string) => {
    const qs = new URLSearchParams({
      vault_id: vaultId,
      symbol,
      timeframe,
    });
    return fetchJson<BarQueryResult>(`/api/bars?${qs.toString()}`);
  },

  /**
   * `GET /api/indicators/catalog` — Retrieves the full library of native Rust, TA-Lib,
   * and `build-A-bot` Lab indicators along with their placement and parameter schemas.
   * @returns Array of `IndicatorCatalogEntry` specs.
   */
  indicatorCatalog: () =>
    fetchJson<IndicatorCatalogEntry[]>("/api/indicators/catalog"),

  /**
   * `POST /api/indicators/compute` — Batch-computes all currently visible stacked
   * indicator instances on the requested `(vaultId, symbol, timeframe)` series in Rust.
   * Hidden instances (`!i.visible`) are filtered out prior to transmission.
   * @returns Array of `IndicatorOutput` curves/histograms ready for main overlay or sub-panes.
   */
  computeIndicators: (
    vaultId: string,
    symbol: string,
    timeframe: string,
    instances: ActiveIndicatorConfig[],
  ) =>
    fetchJson<IndicatorOutput[]>("/api/indicators/compute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        vault_id: vaultId,
        symbol,
        timeframe,
        // Only compute visible indicator layers to save backend work and bandwidth.
        instances: instances
          .filter((i) => i.visible)
          .map((i) => ({
            instance_id: i.instance_id,
            indicator_id: i.indicator_id,
            params: i.params,
          })),
      }),
    }),

  /**
   * `GET /api/strategies/catalog` — Fetches all compiled pure-Rust falsification
   * strategies, their default friction assumptions, kill criteria, and parameter schemas.
   * @returns Array of `StrategySpecMeta` definitions.
   */
  strategyCatalog: () =>
    fetchJson<StrategySpecMeta[]>("/api/strategies/catalog"),

  /**
   * `POST /api/falsification/run` — Executes a compiled pure-Rust strategy inside
   * the In-Sample partition, increments the vault's SQLite DSR trial ledger (and linked
   * hypothesis trial counter), runs walk-forward folds + 2x friction + canary probes,
   * and normalizes the response into a `FalsificationResultView` (`source: "native_strategy"`).
   * @returns Normalized `FalsificationResultView` for scorecard & chart overlays.
   */
  runFalsification: async (payload: {
    vault_id: string;
    symbol: string;
    timeframe: string;
    strategy_id: string;
    params: Record<string, unknown>;
    slippage_bps?: number;
    commission_bps?: number;
    n_folds?: number;
    hypothesis_id?: string;
  }): Promise<FalsificationResultView> => {
    const raw = await fetchJson<{
      run_id: string;
      vault_id: string;
      symbol: string;
      strategy_name: string;
      is_cutoff: string;
      scorecard: FalsificationResultView["scorecard"];
      walk_forward_folds: FalsificationResultView["walk_forward_folds"];
      regime_blocks: FalsificationResultView["regime_blocks"];
      equity_curve: FalsificationResultView["equity_curve"];
      drawdown_curve: FalsificationResultView["drawdown_curve"];
      trade_markers: FalsificationResultView["trade_markers"];
      drawdown_events?: FalsificationResultView["drawdown_events"];
      hypothesis_id?: string | null;
      canary_audit?: FalsificationResultView["canary_audit"];
      ml_fold_boundaries?: FalsificationResultView["ml_fold_boundaries"];
      ml_confidence_curve?: FalsificationResultView["ml_confidence_curve"];
    }>("/api/falsification/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    // Map backend `run_id`/`strategy_name` fields onto the unified view contract.
    return {
      id: raw.run_id,
      title: raw.strategy_name,
      source: "native_strategy",
      vault_id: raw.vault_id,
      symbol: raw.symbol,
      is_cutoff: raw.is_cutoff,
      scorecard: raw.scorecard,
      walk_forward_folds: raw.walk_forward_folds,
      regime_blocks: raw.regime_blocks,
      equity_curve: raw.equity_curve,
      drawdown_curve: raw.drawdown_curve,
      trade_markers: raw.trade_markers,
      drawdown_events: raw.drawdown_events ?? [],
      hypothesis_id: raw.hypothesis_id ?? null,
      canary_audit: raw.canary_audit ?? null,
      ml_fold_boundaries: raw.ml_fold_boundaries ?? [],
      ml_confidence_curve: raw.ml_confidence_curve ?? [],
    };
  },

  /**
   * `GET /api/custom-strategies` — Loads both user-saved SQLite DSL strategies and
   * built-in starter DSL presets for `StrategyBuilder`.
   * @returns `{ saved: CustomStrategyRecord[], presets: DslStrategySpec[] }`.
   */
  listCustomStrategies: () =>
    fetchJson<{ saved: CustomStrategyRecord[]; presets: DslStrategySpec[] }>(
      "/api/custom-strategies",
    ),

  /**
   * `POST /api/custom-strategies` — Upserts a custom `DslStrategySpec` into SQLite
   * without running a backtest.
   * @returns Saved `CustomStrategyRecord` with timestamps.
   */
  saveCustomStrategy: (spec: DslStrategySpec) =>
    fetchJson<CustomStrategyRecord>("/api/custom-strategies", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
    }),

  /**
   * `DELETE /api/custom-strategies/:id` — Permanently deletes a saved custom DSL
   * strategy from SQLite by ID.
   * @returns `{ deleted: boolean, id: string }`.
   */
  deleteCustomStrategy: (id: string) =>
    fetchJson<{ deleted: boolean; id: string }>(
      `/api/custom-strategies/${encodeURIComponent(id)}`,
      { method: "DELETE" },
    ),

  /**
   * `POST /api/custom-strategies/run` — Evaluates a zero-recompile `DslStrategySpec`
   * through the Rust causal DSL engine and full kill-gate suite (optionally saving
   * the spec to SQLite first), returning a normalized `FalsificationResultView`
   * (`source: "dsl_strategy"`).
   * @returns Normalized `FalsificationResultView`.
   */
  runCustomStrategy: async (payload: {
    vault_id: string;
    symbol: string;
    timeframe: string;
    spec: DslStrategySpec;
    save: boolean;
    n_folds?: number;
  }): Promise<FalsificationResultView> => {
    const raw = await fetchJson<{
      run_id: string;
      vault_id: string;
      symbol: string;
      strategy_name: string;
      is_cutoff: string;
      scorecard: FalsificationResultView["scorecard"];
      walk_forward_folds: FalsificationResultView["walk_forward_folds"];
      regime_blocks: FalsificationResultView["regime_blocks"];
      equity_curve: FalsificationResultView["equity_curve"];
      drawdown_curve: FalsificationResultView["drawdown_curve"];
      trade_markers: FalsificationResultView["trade_markers"];
      drawdown_events?: FalsificationResultView["drawdown_events"];
    }>("/api/custom-strategies/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return {
      id: raw.run_id,
      title: raw.strategy_name,
      source: "dsl_strategy",
      vault_id: raw.vault_id,
      symbol: raw.symbol,
      is_cutoff: raw.is_cutoff,
      scorecard: raw.scorecard,
      walk_forward_folds: raw.walk_forward_folds,
      regime_blocks: raw.regime_blocks,
      equity_curve: raw.equity_curve,
      drawdown_curve: raw.drawdown_curve,
      trade_markers: raw.trade_markers,
      drawdown_events: raw.drawdown_events ?? [],
    };
  },

  /**
   * `GET /api/experiments/:runId` — Reloads a full stored experiment payload from
   * SQLite by `run_id`—supporting native runs, DSL runs, and external ML model runs
   * pushed asynchronously by LLM agents via the `submit_external_experiment` MCP tool.
   * @returns Normalized `FalsificationResultView` including any ML retrain fold markers and confidence curves.
   */
  getExperiment: async (runId: string): Promise<FalsificationResultView> => {
    const rec = await fetchJson<{
      run_id: string;
      source: string;
      result: {
        run_id: string;
        vault_id: string;
        symbol: string;
        strategy_name: string;
        is_cutoff: string;
        scorecard: FalsificationResultView["scorecard"];
        walk_forward_folds: FalsificationResultView["walk_forward_folds"];
        regime_blocks: FalsificationResultView["regime_blocks"];
        equity_curve: FalsificationResultView["equity_curve"];
        drawdown_curve: FalsificationResultView["drawdown_curve"];
        trade_markers: FalsificationResultView["trade_markers"];
        drawdown_events?: FalsificationResultView["drawdown_events"];
        hypothesis_id?: string | null;
        canary_audit?: FalsificationResultView["canary_audit"];
        ml_fold_boundaries?: FalsificationResultView["ml_fold_boundaries"];
        ml_confidence_curve?: FalsificationResultView["ml_confidence_curve"];
      };
    }>(`/api/experiments/${encodeURIComponent(runId)}`);
    const raw = rec.result;
    // Infer canonical frontend source tag from the persisted SQLite `source` label.
    return {
      id: raw.run_id,
      title: raw.strategy_name,
      source:
        rec.source.includes("external")
          ? "external_model"
          : rec.source.includes("dsl")
            ? "dsl_strategy"
            : "native_strategy",
      vault_id: raw.vault_id,
      symbol: raw.symbol,
      is_cutoff: raw.is_cutoff,
      scorecard: raw.scorecard,
      walk_forward_folds: raw.walk_forward_folds,
      regime_blocks: raw.regime_blocks,
      equity_curve: raw.equity_curve,
      drawdown_curve: raw.drawdown_curve,
      trade_markers: raw.trade_markers,
      drawdown_events: raw.drawdown_events ?? [],
      hypothesis_id: raw.hypothesis_id ?? null,
      canary_audit: raw.canary_audit ?? null,
      ml_fold_boundaries: raw.ml_fold_boundaries ?? [],
      ml_confidence_curve: raw.ml_confidence_curve ?? [],
    };
  },

  /**
   * `GET /api/hypotheses` — Lists pre-registered research hypotheses and their
   * remaining trial budgets, optionally filtered to a specific `vaultId`.
   * @returns Array of `HypothesisRecord` entries.
   */
  listHypotheses: (vaultId?: string) => {
    const qs = vaultId ? `?vault_id=${encodeURIComponent(vaultId)}` : "";
    return fetchJson<HypothesisRecord[]>(`/api/hypotheses${qs}`);
  },

  /**
   * `POST /api/hypotheses` — Pre-registers a new economic thesis with a fixed
   * `trial_budget` cap in SQLite before running falsification trials.
   * @returns Newly created `HypothesisRecord`.
   */
  openHypothesis: (payload: {
    title: string;
    thesis: string;
    vault_id: string;
    symbol: string;
    timeframe?: string;
    target_metric?: string;
    trial_budget?: number;
  }) =>
    fetchJson<HypothesisRecord>("/api/hypotheses", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  /**
   * `POST /api/hypotheses/:id/close` — Marks an open hypothesis as `"FALSIFIED"`,
   * `"ARCHIVED"`, or `"EXHAUSTED"` so no further trials can be charged against it.
   * @returns Updated `HypothesisRecord`.
   */
  closeHypothesis: (hypothesisId: string, status: "FALSIFIED" | "ARCHIVED" | "EXHAUSTED") =>
    fetchJson<HypothesisRecord>(
      `/api/hypotheses/${encodeURIComponent(hypothesisId)}/close`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status }),
      },
    ),

  /**
   * `POST /api/investigate/drop` — Runs a forensic severe-drop investigation on an
   * In-Sample date (`<= is_cutoff`), returning local RSI/NATR/Volume metrics,
   * matching historical macro shocks, dated RSS news headlines, and a suggested chart note.
   * @returns `DropInvestigationReport` payload.
   */
  investigateDrop: (payload: {
    vault_id: string;
    symbol: string;
    timeframe: string;
    date: string;
    window_days?: number;
    auto_pin_note?: boolean;
  }) =>
    fetchJson<DropInvestigationReport>("/api/investigate/drop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  /**
   * `GET /api/mcp/info` — Retrieves transport URLs, stdio command arguments, and
   * the list of tools exposed by Pyrite's native Rust MCP server.
   * @returns `McpInfo` descriptor.
   */
  getMcpInfo: () => fetchJson<McpInfo>("/api/mcp/info"),

  /**
   * `GET /api/falsification/runs` — Fetches up to 15 most recent cached run
   * summaries from SQLite (optionally scoped to `vaultId`) for quick reload in the drawer.
   * @returns Array of `StrategyRunSummary` rows.
   */
  listRuns: (vaultId?: string) => {
    const qs = vaultId
      ? `?vault_id=${encodeURIComponent(vaultId)}&limit=15`
      : "?limit=15";
    return fetchJson<StrategyRunSummary[]>(`/api/falsification/runs${qs}`);
  },

  /**
   * `GET /api/artifacts` — Lists read-only legacy `build-A-bot` artifacts and
   * standardized JSON/Parquet experiment files discovered under `experiments/`.
   * @returns Array of `ArtifactCatalogEntry` items.
   */
  listArtifacts: () => fetchJson<ArtifactCatalogEntry[]>("/api/artifacts"),

  /**
   * `GET /api/artifacts/load?id=...` — Parses a legacy artifact on the Rust backend
   * (zero Python execution), computes its kill-gate scorecard, and normalizes it
   * into a `FalsificationResultView` (`source: "legacy_artifact"`).
   * @returns Normalized `FalsificationResultView`.
   */
  loadArtifact: async (id: string): Promise<FalsificationResultView> => {
    const raw = await fetchJson<{
      id: string;
      name: string;
      vault_id: string;
      symbol: string;
      is_cutoff: string;
      scorecard: FalsificationResultView["scorecard"];
      walk_forward_folds: FalsificationResultView["walk_forward_folds"];
      regime_blocks: FalsificationResultView["regime_blocks"];
      equity_curve: FalsificationResultView["equity_curve"];
      drawdown_curve: FalsificationResultView["drawdown_curve"];
      trade_markers: FalsificationResultView["trade_markers"];
      drawdown_events?: FalsificationResultView["drawdown_events"];
    }>(`/api/artifacts/load?id=${encodeURIComponent(id)}`);
    return {
      id: raw.id,
      title: raw.name,
      source: "legacy_artifact",
      vault_id: raw.vault_id,
      symbol: raw.symbol,
      is_cutoff: raw.is_cutoff,
      scorecard: raw.scorecard,
      walk_forward_folds: raw.walk_forward_folds,
      regime_blocks: raw.regime_blocks,
      equity_curve: raw.equity_curve,
      drawdown_curve: raw.drawdown_curve,
      trade_markers: raw.trade_markers,
      drawdown_events: raw.drawdown_events ?? [],
    };
  },

  /**
   * `GET /api/drawings` — Loads all SQLite-persisted chart drawings and pinned notes
   * for the active `(vaultId, symbol, timeframe)` chart view.
   * @returns Array of `DrawingRecord` objects.
   */
  listDrawings: (vaultId: string, symbol: string, timeframe: string) => {
    const qs = new URLSearchParams({
      vault_id: vaultId,
      symbol,
      timeframe,
    });
    return fetchJson<DrawingRecord[]>(`/api/drawings?${qs.toString()}`);
  },

  /**
   * `POST /api/drawings` — Inserts or updates a chart drawing or pinned drop-investigation
   * note in SQLite.
   * @returns Persisted `DrawingRecord`.
   */
  upsertDrawing: (drawing: DrawingRecord) =>
    fetchJson<DrawingRecord>("/api/drawings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(drawing),
    }),

  /**
   * `DELETE /api/drawings/:id` — Deletes a single chart drawing from SQLite by ID.
   * @returns `{ deleted: boolean }`.
   */
  deleteDrawing: (id: string) =>
    fetchJson<{ deleted: boolean }>(`/api/drawings/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

  /**
   * `DELETE /api/drawings?vault_id=...&symbol=...&timeframe=...` — Clears every drawing
   * scoped to the specified `(vaultId, symbol, timeframe)` tuple from SQLite.
   * @returns `{ deleted_count: number }`.
   */
  clearDrawings: (vaultId: string, symbol: string, timeframe: string) => {
    const qs = new URLSearchParams({
      vault_id: vaultId,
      symbol,
      timeframe,
    });
    return fetchJson<{ deleted_count: number }>(
      `/api/drawings?${qs.toString()}`,
      { method: "DELETE" },
    );
  },

  /**
   * `GET /api/layout` — Retrieves the user's last persisted workspace state
   * (`vault_id`, `symbol`, `timeframe`, and stacked `indicators`) from SQLite,
   * or `null` on a fresh database.
   * @returns Saved layout map or `null`.
   */
  getLayout: () => fetchJson<Record<string, unknown> | null>("/api/layout"),

  /**
   * `PUT /api/layout` — Persists the active workspace scope and indicator stack
   * to SQLite so browser reloads restore the exact chart setup.
   * @returns `{ saved: boolean }`.
   */
  saveLayout: (state: Record<string, unknown>) =>
    fetchJson<{ saved: boolean }>("/api/layout", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state),
    }),
};

/**
 * Builds the absolute WebSocket endpoint URL (`ws://` or `wss://`) for Pyrite's
 * causal bar-by-bar replay stream (`/api/ws/replay`) matching the current page origin.
 */
export function replayWsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/ws/replay`;
}
