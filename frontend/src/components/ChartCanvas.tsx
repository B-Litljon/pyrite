/**
 * Multi-pane synchronized financial chart canvas and interactive SVG vector overlay.
 *
 * Plain English:
 * Renders the main In-Sample candlestick and volume chart alongside unlimited
 * stacked sub-pane indicators (RSI, MACD, ATR, etc.), strategy trade arrows,
 * walk-forward fold shading, external ML retrain markers, interactive vector
 * drawings (trendlines, levels, zones, Fibonacci retracements, rulers, notes),
 * and synchronized Equity/Drawdown and ML Confidence panes.
 *
 * Exact Mechanisms:
 * 1. Cross-Pane Time-Scale Sync (`childChartsRef` + `isSyncingRef`):
 *    Every sub-pane registers its `lightweight-charts` `IChartApi` instance in
 *    `childChartsRef`. Whenever the user pans or zooms any pane, `syncFromSource`
 *    broadcasts `setVisibleLogicalRange(range)` to the main chart and all sibling
 *    sub-panes while locking `isSyncingRef` to prevent re-entrant feedback loops.
 *
 * 2. Pixel-Locked SVG Coordinate Overlay (`timeToX` / `priceToY` / `viewportTick`):
 *    `lightweight-charts` draws candles onto an HTML5 `<canvas>`, so vector
 *    drawings persisted in SQLite, green/red walk-forward test fold bands (`WF-*`),
 *    and cyan dashed ML retrain boundaries (`ML-F*`) are rendered in an aligned
 *    `<svg className="svg-overlay">` above the main chart. Logical `(time, price)`
 *    anchors are projected to screen `(x, y)` pixels via `timeToX` (with binary-search
 *    nearest-bar logical fallback when timestamps fall outside exact bar ticks)
 *    and `priceToY`, while mouse clicks invert pixels via `pixelToPoint`. Every
 *    pan, zoom, container resize, or bar update increments `viewportTick` to
 *    re-project the SVG overlay in lockstep with the canvas.
 *
 * 3. Mount-Only Sub-Pane Lifecycle (`registerRef` / `onRangeRef` + `[]` Effect):
 *    `IndicatorSubPane`, `EquityDrawdownPane`, and `MlConfidencePane` receive
 *    inline `registerChart` and `onRangeChange` closures from `ChartCanvas`.
 *    Because `viewportTick` re-renders `ChartCanvas` on every frame of a pan/zoom
 *    gesture, putting those callbacks in a sub-pane's `createChart` `useEffect`
 *    dependency array would destroy and recreate every sub-pane `IChartApi` mid-drag.
 *    Storing `registerChart` and `onRangeChange` in mutable `useRef`s updated each
 *    render allows the chart-creation `useEffect` to use an empty `[]` mount-only
 *    dependency array—keeping sub-panes alive and smooth across pan and zoom.
 */
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type LogicalRange,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import type {
  DrawingPoint,
  DrawingRecord,
  DrawingToolType,
  FalsificationResultView,
  IndicatorOutput,
  OhlcvBar,
  WalkForwardFold,
} from "../types";

/**
 * Props passed from `App` to `ChartCanvas`.
 */
interface ChartCanvasProps {
  /** Active blinded vault identifier used to tag newly created drawings. */
  vaultId: string;
  /** Active ticker symbol displayed in the chart header and saved on drawings. */
  symbol: string;
  /** Active Polars resampling interval (`"5m"` .. `"1mo"`). */
  timeframe: string;
  /** Chronological In-Sample OHLCV bars (or causal WebSocket prefix bars during replay). */
  bars: OhlcvBar[];
  /** Computed Rust/TA-Lib indicator outputs split internally into overlays vs. sub-panes. */
  indicators: IndicatorOutput[];
  /** SQLite-persisted vector annotations for `(vaultId, symbol, timeframe)`. */
  drawings: DrawingRecord[];
  /** Currently selected left-toolbar drawing tool (`"cursor"` enables chart pan/zoom). */
  activeTool: DrawingToolType;
  /** Hex stroke/fill color applied to newly created drawings. */
  drawColor: string;
  /** ID of the currently clicked/selected drawing (for highlight & `Delete` key removal). */
  selectedDrawingId: string | null;
  /** Callback fired when a user clicks an existing SVG drawing in cursor mode. */
  onSelectDrawing: (id: string | null) => void;
  /** Callback fired when a 1-click or 2-click drawing (or note) is completed. */
  onCreateDrawing: (drawing: DrawingRecord) => void;
  /** Resets `activeTool` back to `"cursor"` after completing a drawing primitive. */
  onResetTool: () => void;
  /** Active strategy falsification run supplying trade markers, WF bands, equity, and ML curves. */
  falsification: FalsificationResultView | null;
  /** `true` while causal WebSocket replay is streaming bars (suppresses auto-`fitContent` jumps). */
  replayMode: boolean;
}

/** Standard Fibonacci retracement ratios projected between two anchor prices. */
const FIB_LEVELS = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0];

/**
 * Casts a numeric UTC Unix epoch timestamp (in seconds) to `lightweight-charts`'
 * branded `UTCTimestamp` type.
 */
function toUtcTime(sec: number): UTCTimestamp {
  return sec as UTCTimestamp;
}

/**
 * Sorts time-indexed points ascending by `time` and removes duplicate timestamps.
 *
 * Mechanism:
 * `lightweight-charts` throws a runtime assertion error if `series.setData(...)`
 * receives unsorted points or two points sharing the exact same `UTCTimestamp`.
 */
function dedupeAndSort<T extends { time: number }>(arr: T[]): T[] {
  const sorted = [...arr].sort((a, b) => a.time - b.time);
  const out: T[] = [];
  for (const item of sorted) {
    if (out.length === 0 || out[out.length - 1].time !== item.time) {
      out.push(item);
    }
  }
  return out;
}

/**
 * Primary multi-pane chart stack and interactive SVG drawing overlay component.
 */
export const ChartCanvas: React.FC<ChartCanvasProps> = ({
  vaultId,
  symbol,
  timeframe,
  bars,
  indicators,
  drawings,
  activeTool,
  drawColor,
  selectedDrawingId,
  onSelectDrawing,
  onCreateDrawing,
  onResetTool,
  falsification,
  replayMode,
}) => {
  // Imperative handles to the main lightweight-charts instance and its core series
  const mainContainerRef = useRef<HTMLDivElement | null>(null);
  const mainChartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volSeriesRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const overlaySeriesRef = useRef<ISeriesApi<"Line">[]>([]);
  // Registry of mounted sub-pane IChartApi instances keyed by indicator instance_id or "__equity__" / "__ml_conf__"
  const childChartsRef = useRef<Map<string, IChartApi>>(new Map());
  // Re-entrancy guard preventing infinite logical-range sync ping-pong across panes
  const isSyncingRef = useRef(false);

  // Monotonic counter incremented on pan/zoom/resize/data load to re-project SVG coordinates
  const [viewportTick, setViewportTick] = useState(0);
  // First anchor point for 2-click drawing tools (trendline, rect, fib, ruler)
  const [draftPoint, setDraftPoint] = useState<DrawingPoint | null>(null);
  // Live cursor point tracked while previewing an in-progress 2-click draft drawing
  const [hoverPoint, setHoverPoint] = useState<DrawingPoint | null>(null);
  // Floating text-input popover state when placing a 1-click "note" annotation
  const [pendingNote, setPendingNote] = useState<{
    point: DrawingPoint;
    x: number;
    y: number;
    text: string;
  } | null>(null);

  // Latest bars array stored in a ref so memoized coordinate helpers (`[]` deps) always read current timestamps
  const barsRef = useRef<OhlcvBar[]>(bars);
  barsRef.current = bars;

  // Partition computed Rust indicators into main-chart price overlays vs. dedicated bottom sub-panes
  const priceOverlays = useMemo(
    () => indicators.filter((i) => i.placement === "price_overlay"),
    [indicators],
  );
  const subPanes = useMemo(
    () => indicators.filter((i) => i.placement === "sub_pane"),
    [indicators],
  );

  /**
   * Synchronizes the visible horizontal logical bar range across the main chart
   * and every registered sub-pane, then bumps `viewportTick` so the SVG overlay
   * re-projects drawings, walk-forward bands, and ML retrain lines.
   */
  const syncFromSource = useCallback(
    (sourceKey: string, range: LogicalRange | null) => {
      if (!range || isSyncingRef.current) return;
      isSyncingRef.current = true;
      try {
        if (sourceKey !== "main" && mainChartRef.current) {
          mainChartRef.current.timeScale().setVisibleLogicalRange(range);
        }
        for (const [k, ch] of childChartsRef.current.entries()) {
          if (k !== sourceKey) {
            ch.timeScale().setVisibleLogicalRange(range);
          }
        }
      } catch {
        // Ignore transient range sync errors during unmount/resizes
      } finally {
        isSyncingRef.current = false;
      }
      setViewportTick((t) => t + 1);
    },
    [],
  );

  // Initialize main candlestick chart once
  useEffect(() => {
    const el = mainContainerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#0b0f17" },
        textColor: "#94a3b8",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(31, 41, 55, 0.55)" },
        horzLines: { color: "rgba(31, 41, 55, 0.55)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: "#475569", labelBackgroundColor: "#1e293b" },
        horzLine: { color: "#475569", labelBackgroundColor: "#1e293b" },
      },
      rightPriceScale: {
        borderColor: "#1f2937",
      },
      timeScale: {
        borderColor: "#1f2937",
        timeVisible: true,
        secondsVisible: false,
      },
      width: el.clientWidth,
      height: el.clientHeight,
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#ef4444",
      borderUpColor: "#10b981",
      borderDownColor: "#ef4444",
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    });

    const volSeries = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "vol",
    });
    chart.priceScale("vol").applyOptions({
      scaleMargins: { top: 0.84, bottom: 0 },
    });

    chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
      syncFromSource("main", range);
    });

    const ro = new ResizeObserver(() => {
      if (el.clientWidth > 0 && el.clientHeight > 0) {
        chart.applyOptions({ width: el.clientWidth, height: el.clientHeight });
        setViewportTick((t) => t + 1);
      }
    });
    ro.observe(el);

    mainChartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    volSeriesRef.current = volSeries;

    return () => {
      ro.disconnect();
      chart.remove();
      mainChartRef.current = null;
      candleSeriesRef.current = null;
      volSeriesRef.current = null;
      overlaySeriesRef.current = [];
    };
  }, [syncFromSource]);

  // Update OHLCV bars on main chart
  useEffect(() => {
    const cs = candleSeriesRef.current;
    const vs = volSeriesRef.current;
    const ch = mainChartRef.current;
    if (!cs || !vs || !ch) return;

    const cleanBars = dedupeAndSort(bars);
    cs.setData(
      cleanBars.map((b) => ({
        time: toUtcTime(b.time),
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      })),
    );
    vs.setData(
      cleanBars.map((b) => ({
        time: toUtcTime(b.time),
        value: b.volume,
        color:
          b.close >= b.open
            ? "rgba(16, 185, 129, 0.28)"
            : "rgba(239, 68, 68, 0.28)",
      })),
    );
    if (!replayMode && cleanBars.length > 0) {
      ch.timeScale().fitContent();
    }
    setViewportTick((t) => t + 1);
  }, [bars, replayMode]);

  // Update Price Overlay indicators
  useEffect(() => {
    const ch = mainChartRef.current;
    if (!ch) return;

    for (const s of overlaySeriesRef.current) {
      try {
        ch.removeSeries(s);
      } catch {
        // ignore
      }
    }
    overlaySeriesRef.current = [];

    for (const ind of priceOverlays) {
      for (const ser of ind.series) {
        if (ser.style.kind !== "line") continue;
        const lineSeries = ch.addLineSeries({
          color: ser.style.color,
          lineWidth: Math.min(4, Math.max(1, ser.style.width)) as 1 | 2 | 3 | 4,
          lineStyle: ser.style.dashed ? LineStyle.Dashed : LineStyle.Solid,
          priceLineVisible: false,
          lastValueVisible: false,
          crosshairMarkerVisible: false,
        });
        const pts = dedupeAndSort(
          ser.points.filter((p): p is { time: number; value: number } => p.value !== null),
        ).map((p) => ({
          time: toUtcTime(p.time),
          value: p.value,
        }));
        lineSeries.setData(pts);
        overlaySeriesRef.current.push(lineSeries);
      }
    }
  }, [priceOverlays]);

  // Update Strategy Trade Markers on main candles
  useEffect(() => {
    const cs = candleSeriesRef.current;
    if (!cs) return;
    if (!falsification || falsification.trade_markers.length === 0 || bars.length === 0) {
      cs.setMarkers([]);
      return;
    }
    const minT = bars[0].time;
    const maxT = bars[bars.length - 1].time;
    const sortedMarkers: SeriesMarker<Time>[] = [...falsification.trade_markers]
      .filter((m) => m.time >= minT && m.time <= maxT)
      .sort((a, b) => a.time - b.time)
      .map((m) => ({
        time: toUtcTime(m.time),
        position: m.position,
        color: m.color,
        shape: m.shape,
        text: m.text,
      }));
    cs.setMarkers(sortedMarkers);
  }, [falsification, bars]);

  // Coordinate projection helpers for SVG drawings & walk-forward fold shading

  /**
   * Projects a UTC Unix timestamp (seconds) onto an X pixel offset within the main chart.
   * Falls back to binary-searching `barsRef.current` for the nearest bar's logical index
   * when `timeToCoordinate` returns `null` (e.g. fold boundary timestamps between bars).
   */
  const timeToX = useCallback((sec: number): number | null => {
    const ch = mainChartRef.current;
    const bArr = barsRef.current;
    if (!ch || bArr.length === 0) return null;
    const direct = ch.timeScale().timeToCoordinate(toUtcTime(sec));
    if (direct !== null && Number.isFinite(direct)) return direct;

    // Nearest bar logical index fallback
    let lo = 0;
    let hi = bArr.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (bArr[mid].time < sec) lo = mid + 1;
      else hi = mid;
    }
    const fallback = ch.timeScale().logicalToCoordinate(lo as never);
    return fallback !== null && Number.isFinite(fallback) ? fallback : null;
  }, []);

  /**
   * Projects a price level onto a Y pixel offset along the main candlestick price scale.
   */
  const priceToY = useCallback((price: number): number | null => {
    const cs = candleSeriesRef.current;
    if (!cs) return null;
    const y = cs.priceToCoordinate(price);
    return y !== null && Number.isFinite(y) ? y : null;
  }, []);

  /**
   * Inverts a mouse `(x, y)` pixel click inside the SVG overlay into a logical
   * `(time, price)` `DrawingPoint`, snapping to the nearest bar timestamp via
   * `coordinateToLogical` if clicked in empty margin space.
   */
  const pixelToPoint = useCallback((x: number, y: number): DrawingPoint | null => {
    const ch = mainChartRef.current;
    const cs = candleSeriesRef.current;
    const bArr = barsRef.current;
    if (!ch || !cs || bArr.length === 0) return null;

    const price = cs.coordinateToPrice(y);
    if (price === null || !Number.isFinite(price)) return null;

    const rawTime = ch.timeScale().coordinateToTime(x);
    if (typeof rawTime === "number" && Number.isFinite(rawTime)) {
      return { time: rawTime, price };
    }
    const logical = ch.timeScale().coordinateToLogical(x);
    if (logical !== null && Number.isFinite(logical)) {
      const idx = Math.max(0, Math.min(bArr.length - 1, Math.round(logical)));
      return { time: bArr[idx].time, price };
    }
    return null;
  }, []);

  /**
   * Handles clicks on the SVG drawing overlay when a non-cursor tool is active:
   * - `"hline"`: commits immediately on 1 click.
   * - `"note"`: opens the inline `pendingNote` input popover at the clicked coordinate.
   * - `"trendline" | "rect" | "fib" | "ruler"`: records `draftPoint` on click 1 and
   *   commits the 2-point `DrawingRecord` on click 2.
   */
  const handleOverlayClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (activeTool === "cursor") return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const pt = pixelToPoint(x, y);
    if (!pt) return;

    if (activeTool === "hline") {
      onCreateDrawing({
        id: `drw_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        vault_id: vaultId,
        symbol,
        timeframe,
        tool_type: "hline",
        points: [pt],
        style: { color: drawColor, lineWidth: 1.5 },
      });
      onResetTool();
      return;
    }

    if (activeTool === "note") {
      setPendingNote({ point: pt, x, y, text: "" });
      return;
    }

    if (!draftPoint) {
      setDraftPoint(pt);
      setHoverPoint(pt);
    } else {
      onCreateDrawing({
        id: `drw_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        vault_id: vaultId,
        symbol,
        timeframe,
        tool_type: activeTool,
        points: [draftPoint, pt],
        style: { color: drawColor, lineWidth: 1.75 },
      });
      setDraftPoint(null);
      setHoverPoint(null);
      onResetTool();
    }
  };

  /**
   * Updates `hoverPoint` as the cursor moves so 2-click tools render a live
   * rubber-band SVG preview before the second anchor click.
   */
  const handleOverlayMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!draftPoint || activeTool === "cursor") return;
    const rect = e.currentTarget.getBoundingClientRect();
    const pt = pixelToPoint(e.clientX - rect.left, e.clientY - rect.top);
    if (pt) setHoverPoint(pt);
  };

  // Discard any half-finished draft geometry or note popover if tool or chart scope changes
  useEffect(() => {
    setDraftPoint(null);
    setHoverPoint(null);
    setPendingNote(null);
  }, [activeTool, vaultId, symbol, timeframe]);

  /**
   * Finalizes the floating `pendingNote` input into a persisted `"note"` `DrawingRecord`.
   */
  const commitNote = () => {
    if (!pendingNote) return;
    const trimmed = pendingNote.text.trim();
    if (trimmed.length > 0) {
      onCreateDrawing({
        id: `drw_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        vault_id: vaultId,
        symbol,
        timeframe,
        tool_type: "note",
        points: [pendingNote.point],
        style: { color: drawColor, text: trimmed },
      });
    }
    setPendingNote(null);
    onResetTool();
  };

  /**
   * Counts elapsed historical bars between two anchor timestamps for the `"ruler"` tool badge.
   */
  const countBarsBetween = (t1: number, t2: number): number => {
    const lo = Math.min(t1, t2);
    const hi = Math.max(t1, t2);
    let cnt = 0;
    for (const b of bars) {
      if (b.time >= lo && b.time <= hi) cnt++;
    }
    return Math.max(0, cnt - 1);
  };

  /**
   * Projects a persisted or draft `DrawingRecord` from `(time, price)` space into
   * SVG elements (`<line>`, `<rect>`, `<circle>`, `<text>`) aligned over the candles.
   * When `activeTool === "cursor"`, persisted drawings capture pointer clicks for selection.
   */
  const renderDrawing = (d: DrawingRecord, isDraft = false) => {
    const color = d.style.color || "#f59e0b";
    const isSel = !isDraft && selectedDrawingId === d.id;
    const strokeW = isSel ? 2.5 : d.style.lineWidth || 1.6;
    const commonPointer = isDraft ? "none" : activeTool === "cursor" ? "auto" : "none";

    if (d.tool_type === "hline" && d.points.length >= 1) {
      const y = priceToY(d.points[0].price);
      if (y === null) return null;
      return (
        <g
          key={d.id}
          style={{ pointerEvents: commonPointer, cursor: "pointer" }}
          onClick={(ev) => {
            ev.stopPropagation();
            onSelectDrawing(d.id);
          }}
        >
          <line
            x1="0"
            x2="100%"
            y1={y}
            y2={y}
            stroke={color}
            strokeWidth={strokeW}
            strokeDasharray={isSel ? "6 3" : undefined}
          />
          <rect x={8} y={y - 16} width={78} height={15} rx={3} fill="#0b0f17" stroke={color} strokeWidth={1} />
          <text x={13} y={y - 5} fill={color} fontSize={10} fontFamily="monospace">
            {d.points[0].price.toFixed(2)}
          </text>
        </g>
      );
    }

    if (d.tool_type === "note" && d.points.length >= 1) {
      const x = timeToX(d.points[0].time);
      const y = priceToY(d.points[0].price);
      if (x === null || y === null) return null;
      const label = d.style.text || "Note";
      const boxW = Math.max(60, label.length * 7 + 16);
      return (
        <g
          key={d.id}
          style={{ pointerEvents: commonPointer, cursor: "pointer" }}
          onClick={(ev) => {
            ev.stopPropagation();
            onSelectDrawing(d.id);
          }}
        >
          <circle cx={x} cy={y} r={3.5} fill={color} />
          <rect
            x={x + 6}
            y={y - 18}
            width={boxW}
            height={20}
            rx={4}
            fill="rgba(17, 24, 39, 0.92)"
            stroke={isSel ? "#ffffff" : color}
            strokeWidth={1.2}
          />
          <text x={x + 12} y={y - 4} fill="#f8fafc" fontSize={11} fontFamily="monospace">
            {label}
          </text>
        </g>
      );
    }

    if (d.points.length < 2) return null;
    const x1 = timeToX(d.points[0].time);
    const y1 = priceToY(d.points[0].price);
    const x2 = timeToX(d.points[1].time);
    const y2 = priceToY(d.points[1].price);
    if (x1 === null || y1 === null || x2 === null || y2 === null) return null;

    if (d.tool_type === "trendline") {
      return (
        <g
          key={d.id}
          style={{ pointerEvents: commonPointer, cursor: "pointer" }}
          onClick={(ev) => {
            ev.stopPropagation();
            onSelectDrawing(d.id);
          }}
        >
          <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={strokeW} />
          <circle cx={x1} cy={y1} r={3.5} fill={isSel ? "#ffffff" : color} />
          <circle cx={x2} cy={y2} r={3.5} fill={isSel ? "#ffffff" : color} />
        </g>
      );
    }

    if (d.tool_type === "rect") {
      const rx = Math.min(x1, x2);
      const ry = Math.min(y1, y2);
      const rw = Math.max(2, Math.abs(x2 - x1));
      const rh = Math.max(2, Math.abs(y2 - y1));
      return (
        <g
          key={d.id}
          style={{ pointerEvents: commonPointer, cursor: "pointer" }}
          onClick={(ev) => {
            ev.stopPropagation();
            onSelectDrawing(d.id);
          }}
        >
          <rect
            x={rx}
            y={ry}
            width={rw}
            height={rh}
            fill={color}
            fillOpacity={0.14}
            stroke={isSel ? "#ffffff" : color}
            strokeWidth={strokeW}
          />
        </g>
      );
    }

    if (d.tool_type === "fib") {
      const leftX = Math.min(x1, x2);
      const rightX = Math.max(x1, x2);
      const p1 = d.points[0].price;
      const p2 = d.points[1].price;
      return (
        <g
          key={d.id}
          style={{ pointerEvents: commonPointer, cursor: "pointer" }}
          onClick={(ev) => {
            ev.stopPropagation();
            onSelectDrawing(d.id);
          }}
        >
          <line
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={color}
            strokeWidth={1}
            strokeDasharray="4 4"
            opacity={0.7}
          />
          {FIB_LEVELS.map((lvl) => {
            const pLvl = p2 + (p1 - p2) * lvl;
            const yLvl = priceToY(pLvl);
            if (yLvl === null) return null;
            return (
              <g key={lvl}>
                <line
                  x1={leftX}
                  x2={rightX}
                  y1={yLvl}
                  y2={yLvl}
                  stroke={color}
                  strokeWidth={lvl === 0.5 || lvl === 0.618 ? 1.6 : 1}
                  opacity={0.85}
                />
                <text
                  x={rightX + 4}
                  y={yLvl + 3}
                  fill={color}
                  fontSize={10}
                  fontFamily="monospace"
                >
                  {(lvl * 100).toFixed(1)}% ({pLvl.toFixed(2)})
                </text>
              </g>
            );
          })}
        </g>
      );
    }

    if (d.tool_type === "ruler") {
      const rx = Math.min(x1, x2);
      const ry = Math.min(y1, y2);
      const rw = Math.max(2, Math.abs(x2 - x1));
      const rh = Math.max(2, Math.abs(y2 - y1));
      const delta = d.points[1].price - d.points[0].price;
      const pct = d.points[0].price !== 0 ? (delta / d.points[0].price) * 100 : 0;
      const nBars = countBarsBetween(d.points[0].time, d.points[1].time);
      const boxCol = delta >= 0 ? "#10b981" : "#ef4444";
      return (
        <g
          key={d.id}
          style={{ pointerEvents: commonPointer, cursor: "pointer" }}
          onClick={(ev) => {
            ev.stopPropagation();
            onSelectDrawing(d.id);
          }}
        >
          <rect
            x={rx}
            y={ry}
            width={rw}
            height={rh}
            fill={boxCol}
            fillOpacity={0.14}
            stroke={boxCol}
            strokeWidth={1.3}
            strokeDasharray="4 3"
          />
          <rect
            x={rx}
            y={Math.max(4, ry - 22)}
            width={175}
            height={19}
            rx={4}
            fill="rgba(11, 15, 23, 0.92)"
            stroke={boxCol}
            strokeWidth={1}
          />
          <text
            x={rx + 6}
            y={Math.max(17, ry - 9)}
            fill={boxCol}
            fontSize={10}
            fontFamily="monospace"
          >
            {delta >= 0 ? "+" : ""}
            {delta.toFixed(2)} ({pct >= 0 ? "+" : ""}
            {pct.toFixed(2)}%) · {nBars}b
          </text>
        </g>
      );
    }

    return null;
  };

  // Walk-forward fold shading rectangles on main chart.
  // `void viewportTick` binds memo invalidation to pan/zoom/resize events so X coordinates stay synced.
  const foldBands = useMemo(() => {
    void viewportTick;
    if (!falsification || falsification.walk_forward_folds.length === 0) return [];
    return falsification.walk_forward_folds
      .map((f: WalkForwardFold) => {
        const x1 = timeToX(f.test_start_sec);
        const x2 = timeToX(f.test_end_sec);
        if (x1 === null || x2 === null) return null;
        return {
          fold: f,
          x: Math.min(x1, x2),
          width: Math.max(2, Math.abs(x2 - x1)),
        };
      })
      .filter((x): x is { fold: WalkForwardFold; x: number; width: number } => x !== null);
  }, [falsification, timeToX, viewportTick]);

  // Ephemeral 2-point preview record rendered while waiting for the user's second click
  const draftDrawing: DrawingRecord | null =
    draftPoint && hoverPoint && activeTool !== "cursor" && activeTool !== "hline" && activeTool !== "note"
      ? {
          id: "__draft__",
          vault_id: vaultId,
          symbol,
          timeframe,
          tool_type: activeTool,
          points: [draftPoint, hoverPoint],
          style: { color: drawColor, lineWidth: 1.5 },
        }
      : null;

  return (
    <div className="chart-column">
      {/* Main Candlestick + Overlay + Drawing + Fold Shading Pane */}
      <div className="pane-wrapper pane-main">
        <div className="pane-label">
          {symbol} · {timeframe.toUpperCase()} · {bars.length} IS bars
          {activeTool !== "cursor" ? ` · TOOL: ${activeTool.toUpperCase()}` : ""}
        </div>

        <div ref={mainContainerRef} style={{ width: "100%", height: "100%" }} />

        <svg
          className="svg-overlay"
          style={{
            pointerEvents: activeTool === "cursor" ? "none" : "auto",
            cursor: activeTool === "cursor" ? "default" : "crosshair",
          }}
          onClick={handleOverlayClick}
          onMouseMove={handleOverlayMouseMove}
        >
          {/* Walk-forward fold shading */}
          {foldBands.map(({ fold, x, width }) => (
            <g key={`wf_${fold.fold_index}`} style={{ pointerEvents: "none" }}>
              <rect
                x={x}
                y={0}
                width={width}
                height="100%"
                fill={fold.passed ? "rgba(16, 185, 129, 0.07)" : "rgba(239, 68, 68, 0.07)"}
                stroke={fold.passed ? "rgba(16, 185, 129, 0.25)" : "rgba(239, 68, 68, 0.25)"}
                strokeWidth={1}
                strokeDasharray="4 4"
              />
              <text
                x={x + 6}
                y={34}
                fill={fold.passed ? "#10b981" : "#ef4444"}
                fontSize={10}
                fontFamily="monospace"
                opacity={0.85}
              >
                WF-{fold.fold_index} ({fold.test_sharpe_ann >= 0 ? "+" : ""}
                {fold.test_sharpe_ann.toFixed(2)})
              </text>
            </g>
          ))}

          {/* ML Walk-Forward Retrain Fold Boundaries */}
          {(falsification?.ml_fold_boundaries ?? []).map((fb, idx) => {
            const x = timeToX(fb.time);
            if (x === null) return null;
            return (
              <g key={`mlf_${fb.fold_id}_${idx}`} style={{ pointerEvents: "none" }}>
                <line
                  x1={x}
                  y1={0}
                  x2={x}
                  y2="100%"
                  stroke="rgba(34, 211, 238, 0.55)"
                  strokeWidth={1.2}
                  strokeDasharray="3 3"
                />
                <text
                  x={x + 4}
                  y={50}
                  fill="#22d3ee"
                  fontSize={9}
                  fontFamily="monospace"
                >
                  ML-F{fb.fold_id}
                </text>
              </g>
            );
          })}

          {/* Persisted SQLite Drawings */}
          {void viewportTick}
          {drawings.map((d) => renderDrawing(d, false))}
          {draftDrawing && renderDrawing(draftDrawing, true)}
        </svg>

        {pendingNote && (
          <div
            className="note-popover"
            style={{
              left: Math.min(pendingNote.x, 420),
              top: Math.max(12, pendingNote.y - 44),
            }}
          >
            <input
              type="text"
              className="text-input"
              autoFocus
              placeholder="Annotation text..."
              value={pendingNote.text}
              onChange={(e) =>
                setPendingNote({ ...pendingNote, text: e.target.value })
              }
              onKeyDown={(e) => {
                if (e.key === "Enter") commitNote();
                if (e.key === "Escape") setPendingNote(null);
              }}
            />
            <button type="button" className="btn btn-primary btn-sm" onClick={commitNote}>
              Save
            </button>
          </div>
        )}
      </div>

      {/* Synchronized Sub-Panes for Unlimited Stacked Sub-Pane Indicators */}
      {subPanes.map((ind) => (
        <IndicatorSubPane
          key={ind.instance_id}
          output={ind}
          registerChart={(ch) => {
            if (ch) childChartsRef.current.set(ind.instance_id, ch);
            else childChartsRef.current.delete(ind.instance_id);
          }}
          onRangeChange={(r) => syncFromSource(ind.instance_id, r)}
        />
      ))}

      {/* Synchronized Equity & Drawdown Pane */}
      {falsification && falsification.equity_curve.length > 0 && (
        <EquityDrawdownPane
          result={falsification}
          registerChart={(ch) => {
            if (ch) childChartsRef.current.set("__equity__", ch);
            else childChartsRef.current.delete("__equity__");
          }}
          onRangeChange={(r) => syncFromSource("__equity__", r)}
        />
      )}

      {/* Synchronized ML Confidence / Probability Pane (when external model supplies diagnostics) */}
      {falsification &&
        falsification.ml_confidence_curve &&
        falsification.ml_confidence_curve.length > 0 && (
          <MlConfidencePane
            result={falsification}
            registerChart={(ch) => {
              if (ch) childChartsRef.current.set("__ml_conf__", ch);
              else childChartsRef.current.delete("__ml_conf__");
            }}
            onRangeChange={(r) => syncFromSource("__ml_conf__", r)}
          />
        )}
    </div>
  );
};

/**
 * Props for an individual stacked technical indicator sub-pane (e.g. RSI, MACD, NATR).
 */
interface IndicatorSubPaneProps {
  /** Computed indicator series, title, and horizontal reference guide levels. */
  output: IndicatorOutput;
  /** Registers or unregisters this pane's `IChartApi` with `ChartCanvas.childChartsRef`. */
  registerChart: (chart: IChartApi | null) => void;
  /** Notifies `ChartCanvas` when the user pans or zooms inside this sub-pane. */
  onRangeChange: (range: LogicalRange | null) => void;
}

/**
 * Dedicated horizontal chart pane for a single `"sub_pane"` indicator instance.
 *
 * Lifecycle Mechanism:
 * Stores `registerChart` and `onRangeChange` in mutable refs (`registerRef`,
 * `onRangeRef`) updated on every render while initializing `createChart` inside
 * a mount-only `useEffect(..., [])`. This prevents parent `viewportTick` re-renders
 * during pan/zoom from tearing down and recreating the sub-pane canvas.
 */
const IndicatorSubPane: React.FC<IndicatorSubPaneProps> = ({
  output,
  registerChart,
  onRangeChange,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRefs = useRef<(ISeriesApi<"Line"> | ISeriesApi<"Histogram">)[]>([]);
  // Keep latest parent callbacks in refs so the mount-only `[]` effect never goes stale or re-runs on pan/zoom
  const registerRef = useRef(registerChart);
  registerRef.current = registerChart;
  const onRangeRef = useRef(onRangeChange);
  onRangeRef.current = onRangeChange;

  // Mount-only (`[]`) chart creation: preserves sub-pane canvas across pan/zoom re-renders
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#0b0f17" },
        textColor: "#94a3b8",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        fontSize: 10,
      },
      grid: {
        vertLines: { color: "rgba(31, 41, 55, 0.45)" },
        horzLines: { color: "rgba(31, 41, 55, 0.45)" },
      },
      rightPriceScale: { borderColor: "#1f2937" },
      timeScale: { borderColor: "#1f2937", timeVisible: true, secondsVisible: false },
      width: el.clientWidth,
      height: el.clientHeight,
    });
    chart.timeScale().subscribeVisibleLogicalRangeChange((r) => onRangeRef.current(r));
    const ro = new ResizeObserver(() => {
      if (el.clientWidth > 0 && el.clientHeight > 0) {
        chart.applyOptions({ width: el.clientWidth, height: el.clientHeight });
      }
    });
    ro.observe(el);
    chartRef.current = chart;
    registerRef.current(chart);
    return () => {
      ro.disconnect();
      registerRef.current(null);
      chart.remove();
      chartRef.current = null;
      seriesRefs.current = [];
    };
  }, []);

  useEffect(() => {
    const ch = chartRef.current;
    if (!ch) return;
    for (const s of seriesRefs.current) {
      try {
        ch.removeSeries(s);
      } catch {
        // ignore
      }
    }
    seriesRefs.current = [];

    for (const ser of output.series) {
      const style = ser.style;
      if (style.kind === "histogram") {
        const hs = ch.addHistogramSeries({
          color: style.up_color,
          priceLineVisible: false,
          lastValueVisible: false,
        });
        const pts = dedupeAndSort(
          ser.points.filter((p): p is { time: number; value: number; color?: string } => p.value !== null),
        ).map((p) => ({
          time: toUtcTime(p.time),
          value: p.value,
          color: p.color || (p.value >= 0 ? style.up_color : style.down_color),
        }));
        hs.setData(pts);
        seriesRefs.current.push(hs);
      } else {
        const ls = ch.addLineSeries({
          color: style.color,
          lineWidth: Math.min(4, Math.max(1, style.width)) as 1 | 2 | 3 | 4,
          lineStyle: style.dashed ? LineStyle.Dashed : LineStyle.Solid,
          priceLineVisible: false,
        });
        const pts = dedupeAndSort(
          ser.points.filter((p): p is { time: number; value: number } => p.value !== null),
        ).map((p) => ({
          time: toUtcTime(p.time),
          value: p.value,
        }));
        ls.setData(pts);
        for (const lvl of output.reference_lines) {
          ls.createPriceLine({
            price: lvl,
            color: "rgba(148, 163, 184, 0.35)",
            lineWidth: 1,
            lineStyle: LineStyle.Dotted,
            axisLabelVisible: false,
          });
        }
        seriesRefs.current.push(ls);
      }
    }
  }, [output]);

  return (
    <div className="pane-wrapper pane-sub">
      <div className="pane-label">{output.title}</div>
      <div ref={containerRef} style={{ width: "100%", height: "100%" }} />
    </div>
  );
};

/**
 * Shared props for falsification diagnostic sub-panes (`EquityDrawdownPane` and `MlConfidencePane`).
 */
interface EquityDrawdownPaneProps {
  /** Active normalized falsification result supplying equity, drawdown, and ML confidence series. */
  result: FalsificationResultView;
  /** Registers or unregisters this pane's `IChartApi` with `ChartCanvas.childChartsRef`. */
  registerChart: (chart: IChartApi | null) => void;
  /** Notifies `ChartCanvas` when the user pans or zooms inside this sub-pane. */
  onRangeChange: (range: LogicalRange | null) => void;
}

/**
 * Dual-scale sub-pane plotting cumulative strategy equity (gold line, right axis)
 * against underwater drawdown percentage (red shaded area, left axis).
 *
 * Lifecycle Mechanism:
 * Uses the same `registerRef` / `onRangeRef` + mount-only `useEffect(..., [])`
 * pattern as `IndicatorSubPane` so synchronized pan/zoom gestures never destroy
 * or flicker the equity chart instance.
 */
const EquityDrawdownPane: React.FC<EquityDrawdownPaneProps> = ({
  result,
  registerChart,
  onRangeChange,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const eqSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const ddSeriesRef = useRef<ISeriesApi<"Area"> | null>(null);
  // Store parent sync callbacks in refs so `createChart` runs strictly once on mount (`[]`)
  const registerRef = useRef(registerChart);
  registerRef.current = registerChart;
  const onRangeRef = useRef(onRangeChange);
  onRangeRef.current = onRangeChange;

  // Mount-only (`[]`) chart creation for dual-axis Equity + Drawdown curves
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#0b0f17" },
        textColor: "#94a3b8",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        fontSize: 10,
      },
      grid: {
        vertLines: { color: "rgba(31, 41, 55, 0.45)" },
        horzLines: { color: "rgba(31, 41, 55, 0.45)" },
      },
      rightPriceScale: { borderColor: "#1f2937" },
      leftPriceScale: { visible: true, borderColor: "#1f2937" },
      timeScale: { borderColor: "#1f2937", timeVisible: true, secondsVisible: false },
      width: el.clientWidth,
      height: el.clientHeight,
    });

    const eqSeries = chart.addLineSeries({
      color: "#f59e0b",
      lineWidth: 2,
      priceScaleId: "right",
    });
    const ddSeries = chart.addAreaSeries({
      lineColor: "rgba(239, 68, 68, 0.85)",
      topColor: "rgba(239, 68, 68, 0.05)",
      bottomColor: "rgba(239, 68, 68, 0.35)",
      lineWidth: 1,
      priceScaleId: "left",
    });

    chart.timeScale().subscribeVisibleLogicalRangeChange((r) => onRangeRef.current(r));
    const ro = new ResizeObserver(() => {
      if (el.clientWidth > 0 && el.clientHeight > 0) {
        chart.applyOptions({ width: el.clientWidth, height: el.clientHeight });
      }
    });
    ro.observe(el);

    chartRef.current = chart;
    eqSeriesRef.current = eqSeries;
    ddSeriesRef.current = ddSeries;
    registerRef.current(chart);

    return () => {
      ro.disconnect();
      registerRef.current(null);
      chart.remove();
      chartRef.current = null;
      eqSeriesRef.current = null;
      ddSeriesRef.current = null;
    };
  }, []);

  useEffect(() => {
    const eqS = eqSeriesRef.current;
    const ddS = ddSeriesRef.current;
    const ch = chartRef.current;
    if (!eqS || !ddS || !ch) return;

    eqS.setData(
      dedupeAndSort(result.equity_curve).map((p) => ({
        time: toUtcTime(p.time),
        value: p.value,
      })),
    );
    ddS.setData(
      dedupeAndSort(result.drawdown_curve).map((p) => ({
        time: toUtcTime(p.time),
        value: p.value,
      })),
    );
    ch.timeScale().fitContent();
  }, [result]);

  return (
    <div className="pane-wrapper pane-equity">
      <div className="pane-label">
        EQUITY (Gold, Right) &amp; DRAWDOWN % (Red, Left) · {result.title} · SR{" "}
        {result.scorecard.sr_annualized >= 0 ? "+" : ""}
        {result.scorecard.sr_annualized.toFixed(2)} · MaxDD -
        {(result.scorecard.max_drawdown * 100).toFixed(2)}%
      </div>
      <div ref={containerRef} style={{ width: "100%", height: "100%" }} />
    </div>
  );
};

/**
 * Conditional diagnostic sub-pane rendered when an external ML model run
 * (`submit_external_experiment`) includes a bar-by-bar `ml_confidence_curve`
 * alongside a dotted `0.5` neutral probability threshold line.
 *
 * Lifecycle Mechanism:
 * Captures `registerChart` and `onRangeChange` in mutable `useRef`s paired with
 * a mount-only `useEffect(..., [])` so pan/zoom synchronization never destroys
 * the chart instance.
 */
const MlConfidencePane: React.FC<EquityDrawdownPaneProps> = ({
  result,
  registerChart,
  onRangeChange,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const lineRef = useRef<ISeriesApi<"Line"> | null>(null);
  // Store parent sync callbacks in refs so `createChart` runs strictly once on mount (`[]`)
  const registerRef = useRef(registerChart);
  registerRef.current = registerChart;
  const onRangeRef = useRef(onRangeChange);
  onRangeRef.current = onRangeChange;

  // Mount-only (`[]`) chart creation for ML model probability / confidence curve
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#0b0f17" },
        textColor: "#94a3b8",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        fontSize: 10,
      },
      grid: {
        vertLines: { color: "rgba(31, 41, 55, 0.45)" },
        horzLines: { color: "rgba(31, 41, 55, 0.45)" },
      },
      rightPriceScale: { borderColor: "#1f2937" },
      timeScale: { borderColor: "#1f2937", timeVisible: true, secondsVisible: false },
      width: el.clientWidth,
      height: el.clientHeight,
    });
    const ls = chart.addLineSeries({
      color: "#22d3ee",
      lineWidth: 2,
      priceLineVisible: false,
    });
    ls.createPriceLine({
      price: 0.5,
      color: "rgba(148, 163, 184, 0.35)",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      axisLabelVisible: false,
    });
    chart.timeScale().subscribeVisibleLogicalRangeChange((r) => onRangeRef.current(r));
    const ro = new ResizeObserver(() => {
      if (el.clientWidth > 0 && el.clientHeight > 0) {
        chart.applyOptions({ width: el.clientWidth, height: el.clientHeight });
      }
    });
    ro.observe(el);
    chartRef.current = chart;
    lineRef.current = ls;
    registerRef.current(chart);
    return () => {
      ro.disconnect();
      registerRef.current(null);
      chart.remove();
      chartRef.current = null;
      lineRef.current = null;
    };
  }, []);

  useEffect(() => {
    const ls = lineRef.current;
    const ch = chartRef.current;
    if (!ls || !ch) return;
    const pts = dedupeAndSort(result.ml_confidence_curve ?? []).map((p) => ({
      time: toUtcTime(p.time),
      value: p.value,
    }));
    ls.setData(pts);
    ch.timeScale().fitContent();
  }, [result]);

  return (
    <div className="pane-wrapper pane-sub">
      <div className="pane-label">
        ML MODEL CONFIDENCE / PROBABILITY · {result.title} (
        {result.ml_fold_boundaries?.length ?? 0} retrain folds)
      </div>
      <div ref={containerRef} style={{ width: "100%", height: "100%" }} />
    </div>
  );
};
