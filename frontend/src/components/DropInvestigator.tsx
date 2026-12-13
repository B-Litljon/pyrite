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

interface DropInvestigatorProps {
  vaultId: string;
  symbol: string;
  timeframe: string;
  events: DrawdownEvent[];
  onNotePinned: () => void;
}

export const DropInvestigator: React.FC<DropInvestigatorProps> = ({
  vaultId,
  symbol,
  timeframe,
  events,
  onNotePinned,
}) => {
  const [customDate, setCustomDate] = useState("");
  const [loadingDate, setLoadingDate] = useState<string | null>(null);
  const [selectedEvent, setSelectedEvent] = useState<DrawdownEvent | null>(null);
  const [report, setReport] = useState<DropInvestigationReport | null>(null);
  const [noteText, setNoteText] = useState("");
  const [pinStatus, setPinStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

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
