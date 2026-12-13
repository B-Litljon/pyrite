/**
 * Left-rail vector drawing and chart annotation toolbar.
 *
 * Plain English:
 * Gives the researcher one-click access to cursor/pan mode, six technical
 * drawing tools (trendline, horizontal price level, zone rectangle, Fibonacci
 * retracement, price/bar ruler, and text note), a six-color palette, and
 * buttons to delete the selected annotation or clear the active chart's drawings.
 *
 * Mechanism:
 * Operates as a controlled React component owned by `App`. Selecting a non-cursor
 * tool activates pointer capture on `ChartCanvas`'s SVG overlay; completed shapes
 * are persisted to the Rust backend's SQLite `drawings` table (`POST /api/drawings`)
 * scoped to `(vault_id, symbol, timeframe)`, while trash/clear actions invoke
 * `DELETE /api/drawings/:id` and `DELETE /api/drawings?vault_id=...`.
 */
import React from "react";
import {
  MousePointer2,
  TrendingUp,
  Minus,
  Square,
  GitFork,
  Ruler,
  StickyNote,
  Trash2,
  XCircle,
} from "lucide-react";
import type { DrawingToolType } from "../types";

/**
 * Props controlling the active vector tool, color swatch, and SQLite deletion callbacks.
 */
interface DrawingToolbarProps {
  /** Currently active pointer or drawing tool (`"cursor"` allows chart panning/selection). */
  activeTool: DrawingToolType;
  /** Switches the active drawing tool (pressing `Escape` in `App` resets to `"cursor"`). */
  onSelectTool: (tool: DrawingToolType) => void;
  /** Active hex stroke/fill color assigned to newly drawn shapes. */
  drawColor: string;
  /** Updates the active drawing hex color. */
  onChangeColor: (color: string) => void;
  /** ID of the currently selected SVG drawing on `ChartCanvas`, or `null` if none. */
  selectedDrawingId: string | null;
  /** Deletes `selectedDrawingId` from local state and SQLite. */
  onDeleteSelected: () => void;
  /** Total count of persisted drawings on the current `(vault, symbol, timeframe)` chart. */
  drawingCount: number;
  /** Clears all drawings for the current `(vault, symbol, timeframe)` scope from SQLite. */
  onClearAll: () => void;
}

/** Ordered catalog of drawing tools, tooltip instructions, and Lucide icons. */
const TOOLS: {
  id: DrawingToolType;
  label: string;
  icon: React.ComponentType<{ size?: number | string }>;
}[] = [
  { id: "cursor", label: "Cursor / Pan (Esc)", icon: MousePointer2 },
  { id: "trendline", label: "Trendline (2 clicks)", icon: TrendingUp },
  { id: "hline", label: "Horizontal Level (1 click)", icon: Minus },
  { id: "rect", label: "Zone Rectangle (2 clicks)", icon: Square },
  { id: "fib", label: "Fibonacci Retracement (2 clicks)", icon: GitFork },
  { id: "ruler", label: "Ruler / Measure (2 clicks)", icon: Ruler },
  { id: "note", label: "Text Note (1 click)", icon: StickyNote },
];

/** High-contrast dark-theme hex color swatches available for chart annotations. */
const COLORS = ["#f59e0b", "#38bdf8", "#10b981", "#ef4444", "#c084fc", "#f8fafc"];

/**
 * Vertical left-hand toolbar rendering drawing mode buttons, color swatches, and delete actions.
 */
export const DrawingToolbar: React.FC<DrawingToolbarProps> = ({
  activeTool,
  onSelectTool,
  drawColor,
  onChangeColor,
  selectedDrawingId,
  onDeleteSelected,
  drawingCount,
  onClearAll,
}) => {
  return (
    <aside className="drawing-toolbar" aria-label="Drawing Tools">
      {/* Drawing tool selector buttons */}
      {TOOLS.map((t) => {
        const Icon = t.icon;
        return (
          <button
            key={t.id}
            type="button"
            title={t.label}
            className={`tool-btn ${activeTool === t.id ? "active" : ""}`}
            onClick={() => onSelectTool(t.id)}
          >
            <Icon size={16} />
          </button>
        );
      })}

      <div className="tool-divider" />

      {/* 2x3 accent color picker grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(2, 12px)",
          gap: 4,
          padding: "2px 0",
        }}
        title="Drawing Color"
      >
        {COLORS.map((c) => (
          <button
            key={c}
            type="button"
            onClick={() => onChangeColor(c)}
            style={{
              width: 12,
              height: 12,
              borderRadius: "50%",
              background: c,
              border: drawColor === c ? "2px solid #ffffff" : "1px solid #334155",
              cursor: "pointer",
              padding: 0,
            }}
            title={`Color ${c}`}
          />
        ))}
      </div>

      <div className="tool-divider" />

      {/* Delete selected shape or clear all drawings for the current chart scope */}
      <button
        type="button"
        className="tool-btn"
        title="Delete Selected Drawing"
        disabled={!selectedDrawingId}
        onClick={onDeleteSelected}
        style={{
          color: selectedDrawingId ? "#ef4444" : undefined,
          opacity: selectedDrawingId ? 1 : 0.35,
        }}
      >
        <Trash2 size={15} />
      </button>

      <button
        type="button"
        className="tool-btn"
        title={`Clear All Drawings (${drawingCount})`}
        disabled={drawingCount === 0}
        onClick={onClearAll}
        style={{
          opacity: drawingCount > 0 ? 0.85 : 0.3,
        }}
      >
        <XCircle size={15} />
      </button>
    </aside>
  );
};
