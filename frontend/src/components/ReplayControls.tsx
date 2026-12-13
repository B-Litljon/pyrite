/**
 * Transport control bar for zero-lookahead Causal WebSocket Replay.
 *
 * Plain English:
 * Lets the researcher enter a strict historical bar-by-bar replay mode—playing,
 * pausing, stepping forward `+1 Bar`, changing playback speed (`1x` to `100x`),
 * jumping to a specific In-Sample date, or scrubbing a bar-index slider.
 *
 * Mechanism:
 * Instead of merely hiding future candles on the client (where future prices
 * or full-sample indicator values could leak), toggling replay opens a stateful
 * `/api/ws/replay` WebSocket session on the Rust server. Each transport button
 * dispatches a JSON command (`play`, `pause`, `step`, `set_speed`, `seek_date`,
 * `seek_index`) over the socket, and the Rust backend streams back only bars
 * `0..=cursor` (clamped at `isCutoff`) alongside causally recomputed indicators.
 */
import React, { useState } from "react";
import { Play, Pause, SkipForward, Radio, Calendar, Square } from "lucide-react";

/**
 * Props connecting `ReplayControls` to `App`'s `/api/ws/replay` WebSocket state machine.
 */
interface ReplayControlsProps {
  /** Whether Causal WebSocket Replay mode is currently enabled. */
  active: boolean;
  /** Whether the `/api/ws/replay` WebSocket handshake is open and live. */
  connected: boolean;
  /** Whether the server-side replay ticker is actively streaming `bar_tick` frames. */
  playing: boolean;
  /** Current server playback multiplier (`1`, `5`, `25`, or `100` bars/sec). */
  speed: number;
  /** Zero-based index of the latest revealed historical bar in the IS series. */
  cursor: number;
  /** Total number of In-Sample bars available up to `isCutoff`. */
  totalBars: number;
  /** ISO date string of the bar currently at `cursor`. */
  currentDate: string;
  /** Hard In-Sample cutoff date (`YYYY-MM-DD`), used to cap the `<input type="date">` picker. */
  isCutoff: string;
  /** Enters or exits Causal WebSocket Replay mode (opening or closing the socket). */
  onToggleReplay: () => void;
  /** Sends `{ type: "play" }` over the WebSocket. */
  onPlay: () => void;
  /** Sends `{ type: "pause" }` over the WebSocket. */
  onPause: () => void;
  /** Sends `{ type: "step" }` to reveal strictly one additional historical bar. */
  onStep: () => void;
  /** Sends `{ type: "set_speed", speed }` to adjust tick cadence on the Rust server. */
  onSetSpeed: (speed: number) => void;
  /** Sends `{ type: "seek_date", date }` to reset the server cursor to a specific IS date. */
  onSeekDate: (date: string) => void;
  /** Sends `{ type: "seek_index", index }` when dragging the timeline range scrubber. */
  onSeekIndex: (idx: number) => void;
}

/** Supported causal replay playback speed multipliers. */
const SPEEDS = [1, 5, 25, 100];

/**
 * Horizontal transport strip rendered directly beneath the top header bar.
 */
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
  // Local controlled input value for the YYYY-MM-DD jump-to-date picker
  const [seekDateInput, setSeekDateInput] = useState("");

  return (
    <div className="replay-bar">
      {/* Master toggle entering or exiting the live WebSocket replay session */}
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
          {/* Connection status badge confirming zero future-bar transmission */}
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

          {/* Play / Pause and single-bar step controls */}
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

          {/* Playback speed multiplier buttons */}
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

          {/* Calendar seek input hard-capped at `isCutoff` so OOS dates cannot be requested */}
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

          {/* Bar-index scrubber slider */}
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

          {/* Current causal bar cursor readout */}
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
