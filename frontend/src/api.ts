import type {
  ActiveIndicatorConfig,
  ArtifactCatalogEntry,
  BarQueryResult,
  DrawingRecord,
  FalsificationResultView,
  HealthResponse,
  IndicatorCatalogEntry,
  IndicatorOutput,
  StrategyRunSummary,
  StrategySpecMeta,
  VaultMetadata,
} from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.error) detail = body.error;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetchJson<HealthResponse>("/api/health"),

  listVaults: () => fetchJson<VaultMetadata[]>("/api/vaults"),

  getBars: (vaultId: string, symbol: string, timeframe: string) => {
    const qs = new URLSearchParams({
      vault_id: vaultId,
      symbol,
      timeframe,
    });
    return fetchJson<BarQueryResult>(`/api/bars?${qs.toString()}`);
  },

  indicatorCatalog: () =>
    fetchJson<IndicatorCatalogEntry[]>("/api/indicators/catalog"),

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
        instances: instances
          .filter((i) => i.visible)
          .map((i) => ({
            instance_id: i.instance_id,
            indicator_id: i.indicator_id,
            params: i.params,
          })),
      }),
    }),

  strategyCatalog: () =>
    fetchJson<StrategySpecMeta[]>("/api/strategies/catalog"),

  runFalsification: async (payload: {
    vault_id: string;
    symbol: string;
    timeframe: string;
    strategy_id: string;
    params: Record<string, unknown>;
    slippage_bps?: number;
    commission_bps?: number;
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
    }>("/api/falsification/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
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
    };
  },

  listRuns: (vaultId?: string) => {
    const qs = vaultId
      ? `?vault_id=${encodeURIComponent(vaultId)}&limit=15`
      : "?limit=15";
    return fetchJson<StrategyRunSummary[]>(`/api/falsification/runs${qs}`);
  },

  listArtifacts: () => fetchJson<ArtifactCatalogEntry[]>("/api/artifacts"),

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
    };
  },

  listDrawings: (vaultId: string, symbol: string, timeframe: string) => {
    const qs = new URLSearchParams({
      vault_id: vaultId,
      symbol,
      timeframe,
    });
    return fetchJson<DrawingRecord[]>(`/api/drawings?${qs.toString()}`);
  },

  upsertDrawing: (drawing: DrawingRecord) =>
    fetchJson<DrawingRecord>("/api/drawings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(drawing),
    }),

  deleteDrawing: (id: string) =>
    fetchJson<{ deleted: boolean }>(`/api/drawings/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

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

  getLayout: () => fetchJson<Record<string, unknown> | null>("/api/layout"),

  saveLayout: (state: Record<string, unknown>) =>
    fetchJson<{ saved: boolean }>("/api/layout", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state),
    }),
};

export function replayWsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/ws/replay`;
}
