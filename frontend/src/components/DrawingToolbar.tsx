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

interface DrawingToolbarProps {
  activeTool: DrawingToolType;
  onSelectTool: (tool: DrawingToolType) => void;
  drawColor: string;
  onChangeColor: (color: string) => void;
  selectedDrawingId: string | null;
  onDeleteSelected: () => void;
  drawingCount: number;
  onClearAll: () => void;
}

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

const COLORS = ["#f59e0b", "#38bdf8", "#10b981", "#ef4444", "#c084fc", "#f8fafc"];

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
