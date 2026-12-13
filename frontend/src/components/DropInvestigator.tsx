/**
 * Forensic severe-drawdown and single-bar price shock investigator (`DropInvestigator`).
 *
 * Plain English:
 * Helps the researcher answer "What happened during this crash or worst bar?"
 * without leaving the workbench or leaking Out-of-Sample data. Lists major
 * drawdown episodes from the active falsification run (including SHAP feature
 * drivers when an external ML model was evaluated), accepts any manual
 * In-Sample `YYYY-MM-DD` date query, displays bar RSI/NATR/volume spikes,
 * matched macro regime shocks, and dated RSS headlines, and lets the user pin
 * a forensic note directly onto that candle on `ChartCanvas`.
 *
 * Mechanism:
 * - Invokes `POST /api/investigate/drop`, where `pyrite-core` enforces the
 *   vault's hard `is_cutoff` ceiling so OOS dates cannot be probed.
 * - Combines backend technical/macro/RSS context (`DropInvestigationReport`)
 *   with client-side `DrawdownEvent` ML diagnostics (`worst_bar_prob`,
 *   `worst_bar_confidence`, `worst_bar_drivers`) attached to MCP-submitted runs.
 * - Pinning a note writes a `"note"` `DrawingRecord` anchored at
 *   `(target_time, target_price)` into SQLite via `POST /api/drawings` and fires
 *   `onNotePinned()` so `App` refreshes `ChartCanvas`'s SVG drawing layer.
 */
import React, { useState } from "react";
import {
  AlertTriangle,
  Newspaper,
  Pin,
  ExternalLink,
  Search,
} from "lucide-react";
import { api } from "../api";
import type { DrawdownEvent, DropInvestigationReport } from "../types";

/**
 * Props passed from `FalsificationPanel` to `DropInvestigator`.
 */
interface DropInvestigatorProps {
  /** Active blinded vault ID (`dataset_id`) used to scope drop queries. */
  vaultId: string;
  /** Active ticker symbol under investigation. */
  symbol: string;
  /** Active Polars resampling interval (`"5m"` .. `"1mo"`). */
  timeframe: string;
  /** Major peak-to-trough drawdown episodes extracted from the active falsification run. */
  events: DrawdownEvent[];
  /** Callback fired after pinning a note to SQLite so `App` reloads chart drawings. */
  onNotePinned: () => void;
}

/**
 * Severe-drop forensic lookup card and one-click chart annotation pinner.
 */
export const DropInvestigator: React.FC<DropInvestigatorProps> = ({
  vaultId,
  symbol,
  timeframe,
  events,
  onNotePinned,
}) => {
  // Controlled text input for arbitrary In-Sample date queries (YYYY-MM-DD)
  const [customDate, setCustomDate] = useState("");
  // Date string currently being fetched (disables buttons and shows "..." on matching row)
  const [loadingDate, setLoadingDate] = useState<string | null>(null);
  // Drawdown episode associated with the active investigation (carries optional ML SHAP drivers)
  const [selectedEvent, setSelectedEvent] = useState<DrawdownEvent | null>(null);
  // Latest forensic report returned by `POST /api/investigate/drop`
  const [report, setReport] = useState<DropInvestigationReport | null>(null);
  // Editable annotation text pre-filled from `report.suggested_note` before pinning
  const [noteText, setNoteText] = useState("");
  // Confirmation banner shown after persisting a note to SQLite
  const [pinStatus, setPinStatus] = useState<string | null>(null);
  // Backend error banner (e.g. if the user queries a date beyond `is_cutoff`)
  const [error, setError] = useState<string | null>(null);

  /**
   * Requests a +/- 2-day forensic drop report from `POST /api/investigate/drop`
   * for `date` and populates the editable `noteText` draft with `res.suggested_note`.
   */
  const runInvestigation = async (date: string, ev?: DrawdownEvent) => {
    if (!date.trim() || !vaultId || !symbol) return;
    setLoadingDate(date);
    setSelectedEvent(ev ?? null);
    setError(null);
    setPinStatus(null);
    try {
      const res = await api.investigateDrop({
        vault_id: vaultId,
        symbol,
        timeframe,
        date: date.trim(),
        window_days: 2,
        auto_pin_note: false,
      });
      setReport(res);
      setNoteText(res.suggested_note);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoadingDate(null);
    }
  };

  /**
   * Persists `noteText` into SQLite (`POST /api/drawings`) as a red `"note"`
   * `DrawingRecord` anchored directly at `(report.target_time, report.target_price)`
   * and triggers `onNotePinned()` so the note appears immediately on `ChartCanvas`.
   */
  const handlePinNote = async () => {
    if (!report || !noteText.trim()) return;
    setPinStatus(null);
    try {
      await api.upsertDrawing({
        id: `drop_note_${symbol}_${report.target_time}_${Date.now().toString().slice(-4)}`,
        vault_id: report.vault_id,
        symbol: report.symbol,
        timeframe: report.timeframe,
        tool_type: "note",
        points: [{ time: report.target_time, price: report.target_price }],
        style: {
          color: "#ef4444",
          lineWidth: 2,
          text: noteText.trim(),
        },
      });
      setPinStatus(`Pinned note onto ${report.target_date} candle!`);
      onNotePinned();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="card">
      <div className="card-header">
        <span
          className="card-title"
          style={{ display: "flex", alignItems: "center", gap: 6 }}
        >
          <AlertTriangle size={14} color="#ef4444" />
          Severe-Drop Investigator (News &amp; Macro)
        </span>
      </div>

      {/* Drawdown episodes extracted from the active strategy run (with optional ML SHAP preview) */}
      {events.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
          {events.map((ev) => (
            <div
              key={ev.event_id}
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 6,
                padding: "5px 7px",
                borderRadius: 6,
                background: "#0f172a",
                border: "1px solid #1e293b",
                fontSize: 11,
              }}
            >
              <div style={{ minWidth: 0 }}>
                <div className="mono" style={{ color: "#ef4444", fontWeight: 600 }}>
                  -{ev.drawdown_pct.toFixed(2)}% DD · Worst {ev.worst_bar_date} (
                  {ev.worst_bar_return_pct.toFixed(2)}%)
                </div>
                <div className="mono" style={{ fontSize: 10, color: "#64748b" }}>
                  {ev.peak_date} → {ev.trough_date} ({ev.duration_bars} bars)
                </div>
                {ev.worst_bar_drivers && ev.worst_bar_drivers.length > 0 && (
                  <div className="mono" style={{ fontSize: 9, color: "#22d3ee", marginTop: 2 }}>
                    SHAP:{" "}
                    {ev.worst_bar_drivers
                      .slice(0, 3)
                      .map((d) => `${d.feature} (${d.contribution >= 0 ? "+" : ""}${d.contribution.toFixed(2)})`)
                      .join(" · ")}
                  </div>
                )}
              </div>
              <button
                type="button"
                className="btn btn-sm"
                disabled={loadingDate !== null}
                onClick={() => runInvestigation(ev.worst_bar_date, ev)}
              >
                <Newspaper size={11} />
                {loadingDate === ev.worst_bar_date ? "..." : "Investigate"}
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Manual IS date lookup */}
      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
        <input
          type="text"
          className="text-input mono"
          style={{ flex: 1, fontSize: 11 }}
          placeholder="Investigate any IS date (YYYY-MM-DD)..."
          value={customDate}
          onChange={(e) => setCustomDate(e.target.value)}
        />
        <button
          type="button"
          className="btn btn-sm"
          disabled={!customDate.trim() || loadingDate !== null}
          onClick={() => runInvestigation(customDate)}
        >
          <Search size={11} /> Check
        </button>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {/* Forensic report card: bar technicals, ML diagnostics, macro shocks, RSS links, and chart note pinner */}
      {report && (
        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 8,
            padding: 8,
            borderRadius: 6,
            background: "#0b1120",
            border: "1px solid #334155",
          }}
        >
          <div className="param-head mono" style={{ fontSize: 11 }}>
            <strong style={{ color: "#f8fafc" }}>
              {report.symbol} @ {report.target_date}
            </strong>
            <span
              style={{
                color: report.bar_return_pct >= 0 ? "#10b981" : "#ef4444",
                fontWeight: 600,
              }}
            >
              {report.bar_return_pct >= 0 ? "+" : ""}
              {report.bar_return_pct.toFixed(2)}% (close {report.target_price.toFixed(2)})
            </span>
          </div>

          <div className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
            RSI(14): {report.rsi_14 !== null ? report.rsi_14.toFixed(1) : "—"} ·
            NATR(14): {report.natr_14 !== null ? `${report.natr_14.toFixed(2)}%` : "—"} ·
            VolRel: {report.vol_rel !== null ? `${report.vol_rel.toFixed(2)}x` : "—"}
          </div>

          {/* Optional external ML probability & SHAP attributions on the worst drawdown bar */}
          {selectedEvent &&
            ((selectedEvent.worst_bar_drivers && selectedEvent.worst_bar_drivers.length > 0) ||
              selectedEvent.worst_bar_prob != null) && (
              <div
                style={{
                  padding: "5px 7px",
                  borderRadius: 4,
                  background: "rgba(34, 211, 238, 0.08)",
                  border: "1px solid rgba(34, 211, 238, 0.25)",
                  fontSize: 10,
                }}
              >
                <div style={{ fontWeight: 600, color: "#22d3ee", marginBottom: 3 }}>
                  ML Model Diagnostics on Worst Bar
                  {selectedEvent.worst_bar_prob != null
                    ? ` · P=${selectedEvent.worst_bar_prob.toFixed(3)}`
                    : ""}
                  {selectedEvent.worst_bar_confidence != null
                    ? ` · Conf=${selectedEvent.worst_bar_confidence.toFixed(3)}`
                    : ""}
                </div>
                {selectedEvent.worst_bar_drivers?.map((d, idx) => (
                  <div key={idx} className="mono" style={{ color: "#cbd5e1" }}>
                    {idx + 1}. {d.feature}:{" "}
                    <span style={{ color: d.contribution >= 0 ? "#10b981" : "#ef4444" }}>
                      {d.contribution >= 0 ? "+" : ""}
                      {d.contribution.toFixed(4)}
                    </span>
                  </div>
                ))}
              </div>
            )}

          {/* Offline curated historical macro / regime shock catalog matches */}
          {report.macro_events.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <div style={{ fontSize: 10, fontWeight: 600, color: "#f59e0b" }}>
                Macro / Regime Shock Match:
              </div>
              {report.macro_events.map((m, idx) => (
                <div
                  key={idx}
                  style={{
                    fontSize: 11,
                    padding: "4px 6px",
                    borderRadius: 4,
                    background: "rgba(245, 158, 11, 0.1)",
                    border: "1px solid rgba(245, 158, 11, 0.28)",
                  }}
                >
                  <div style={{ fontWeight: 600, color: "#fbbf24" }}>
                    [{m.date}] {m.title} ({m.category})
                  </div>
                  <div style={{ color: "#cbd5e1", fontSize: 10 }}>{m.summary}</div>
                </div>
              ))}
            </div>
          )}

          {/* Dated external RSS news headlines around `target_date` */}
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div className="param-head" style={{ fontSize: 10 }}>
              <span style={{ fontWeight: 600, color: "#38bdf8" }}>
                Dated News Headlines
              </span>
              <span className="mono" style={{ color: "#64748b" }}>
                {report.news_status}
              </span>
            </div>
            {report.news_headlines.length === 0 ? (
              <div style={{ fontSize: 10, color: "#64748b" }}>
                No RSS headlines returned for this window (use your connected LLM via Pyrite MCP `investigate_drop_news` or web search for deep archival coverage).
              </div>
            ) : (
              report.news_headlines.map((h, i) => (
                <a
                  key={i}
                  href={h.link}
                  target="_blank"
                  rel="noreferrer"
                  style={{
                    fontSize: 10,
                    color: "#cbd5e1",
                    textDecoration: "none",
                    display: "flex",
                    justifyContent: "space-between",
                    gap: 6,
                    padding: "3px 4px",
                    borderRadius: 4,
                    background: "#0f172a",
                  }}
                >
                  <span>
                    {h.title}{" "}
                    <span style={{ color: "#64748b" }}>— {h.source}</span>
                  </span>
                  <ExternalLink size={10} style={{ flexShrink: 0, marginTop: 2 }} />
                </a>
              ))
            )}
          </div>

          {/* Editable annotation input & one-click SQLite chart note pin button */}
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <input
              type="text"
              className="text-input"
              style={{ flex: 1, fontSize: 11 }}
              value={noteText}
              onChange={(e) => setNoteText(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={handlePinNote}
            >
              <Pin size={11} /> Pin to Chart
            </button>
          </div>
          {pinStatus && (
            <div style={{ fontSize: 10, color: "#10b981" }}>{pinStatus}</div>
          )}
        </div>
      )}
    </div>
  );
};
