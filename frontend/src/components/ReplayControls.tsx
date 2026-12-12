import React, { useState } from "react";
import { Play, Pause, SkipForward, Radio, Calendar, Square } from "lucide-react";

interface ReplayControlsProps {
  active: boolean;
  connected: boolean;
  playing: boolean;
  speed: number;
  cursor: number;
  totalBars: number;
  currentDate: string;
  isCutoff: string;
  onToggleReplay: () => void;
  onPlay: () => void;
  onPause: () => void;
  onStep: () => void;
  onSetSpeed: (speed: number) => void;
  onSeekDate: (date: string) => void;
  onSeekIndex: (idx: number) => void;
}

const SPEEDS = [1, 5, 25, 100];

export const ReplayControls: React.FC<ReplayControlsProps> = ({
  active,
  connected,
  playing,
  speed,
  cursor,
  totalBars,
  currentDate,
  isCutoff,
  onToggleReplay,
  onPlay,
  onPause,
  onStep,
  onSetSpeed,
  onSeekDate,
  onSeekIndex,
}) => {
  const [seekDateInput, setSeekDateInput] = useState("");

  return (
    <div className="replay-bar">
      <button
        type="button"
        className={`btn btn-sm ${active ? "btn-primary" : ""}`}
        onClick={onToggleReplay}
      >
        {active ? <Square size={12} /> : <Radio size={12} />}
        {active ? "Exit Causal Replay" : "Causal WS Replay"}
      </button>

      {active ? (
        <>
          <span className="replay-pill">
            <span
              style={{
                width: 7,
                height: 7,
                borderRadius: "50%",
                background: connected ? "#10b981" : "#f59e0b",
              }}
            />
            {connected ? "WS LIVE · ZERO LOOKAHEAD" : "CONNECTING..."}
          </span>

          <button
            type="button"
            className="btn btn-sm"
            onClick={playing ? onPause : onPlay}
            disabled={!connected}
          >
            {playing ? <Pause size={12} /> : <Play size={12} />}
            {playing ? "Pause" : "Play"}
          </button>

          <button
            type="button"
            className="btn btn-sm"
            onClick={onStep}
            disabled={!connected || cursor + 1 >= totalBars}
            title="Advance strictly +1 historical bar"
          >
            <SkipForward size={12} />
            +1 Bar
          </button>

          <div className="tf-group">
            {SPEEDS.map((sp) => (
              <button
                key={sp}
                type="button"
                className={`tf-btn ${speed === sp ? "active" : ""}`}
                onClick={() => onSetSpeed(sp)}
                disabled={!connected}
              >
                {sp}x
              </button>
            ))}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <Calendar size={12} color="#94a3b8" />
            <input
              type="date"
              className="text-input mono"
              style={{ padding: "2px 6px", fontSize: 11 }}
              max={isCutoff}
              value={seekDateInput}
              onChange={(e) => setSeekDateInput(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-sm"
              disabled={!connected || !seekDateInput}
              onClick={() => onSeekDate(seekDateInput)}
            >
              Seek
            </button>
          </div>

          <div
            style={{
              flex: 1,
              display: "flex",
              alignItems: "center",
              gap: 8,
              maxWidth: 320,
            }}
          >
            <input
              type="range"
              min={0}
              max={Math.max(0, totalBars - 1)}
              value={cursor}
              onChange={(e) => onSeekIndex(Number(e.target.value))}
              disabled={!connected || totalBars <= 1}
            />
          </div>

          <span className="mono" style={{ fontSize: 11, color: "#e2e8f0" }}>
            Bar {cursor + 1} / {totalBars} · {currentDate || "—"}
          </span>
        </>
      ) : (
        <span style={{ fontSize: 11, color: "#64748b" }}>
          Full In-Sample view active (truncated at {isCutoff}). Toggle Causal WS Replay to stream bars one-by-one with zero future bars transmitted.
        </span>
      )}
    </div>
  );
};
