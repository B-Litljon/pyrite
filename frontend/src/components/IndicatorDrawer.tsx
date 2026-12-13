import React, { useMemo, useState } from "react";
import { Plus, Eye, EyeOff, Trash2, Layers, Search } from "lucide-react";
import type {
  ActiveIndicatorConfig,
  IndicatorCatalogEntry,
  ParamSchema,
} from "../types";

interface IndicatorDrawerProps {
  catalog: IndicatorCatalogEntry[];
  activeIndicators: ActiveIndicatorConfig[];
  onAdd: (entry: IndicatorCatalogEntry) => void;
  onUpdateParam: (instanceId: string, key: string, value: unknown) => void;
  onToggleVisible: (instanceId: string) => void;
  onRemove: (instanceId: string) => void;
}

export const IndicatorDrawer: React.FC<IndicatorDrawerProps> = ({
  catalog,
  activeIndicators,
  onAdd,
  onUpdateParam,
  onToggleVisible,
  onRemove,
}) => {
  const [selectedCategory, setSelectedCategory] = useState<string>("ALL");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [selectedId, setSelectedId] = useState<string>("");

  const categories = useMemo(() => {
    const seen = new Set<string>();
    const list: string[] = [];
    for (const item of catalog) {
      const cat = item.category || "Pyrite Core";
      if (!seen.has(cat)) {
        seen.add(cat);
        list.push(cat);
      }
    }
    return list;
  }, [catalog]);

  const filteredCatalog = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return catalog.filter((item) => {
      if (selectedCategory !== "ALL" && item.category !== selectedCategory) {
        return false;
      }
      if (!q) return true;
      return (
        item.name.toLowerCase().includes(q) ||
        item.id.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q) ||
        item.description.toLowerCase().includes(q)
      );
    });
  }, [catalog, selectedCategory, searchQuery]);

  const effectiveId =
    filteredCatalog.some((c) => c.id === selectedId)
      ? selectedId
      : filteredCatalog[0]?.id || "";
  const selectedEntry = filteredCatalog.find((c) => c.id === effectiveId);

  const renderParamControl = (
    inst: ActiveIndicatorConfig,
    schema: ParamSchema,
  ) => {
    const val = inst.params[schema.key] ?? schema.default_value;
    const pt = schema.param_type;

    if (pt.kind === "int" || pt.kind === "float") {
      const numVal = Number(val ?? schema.default_value);
      return (
        <div key={schema.key} className="param-row">
          <div className="param-head">
            <span title={schema.description}>{schema.label}</span>
            <span className="mono" style={{ color: "#f1f5f9" }}>
              {pt.kind === "float" ? numVal.toFixed(2) : numVal}
            </span>
          </div>
          <input
            type="range"
            min={pt.min}
            max={pt.max}
            step={pt.step}
            value={numVal}
            onChange={(e) =>
              onUpdateParam(
                inst.instance_id,
                schema.key,
                pt.kind === "int"
                  ? parseInt(e.target.value, 10)
                  : parseFloat(e.target.value),
              )
            }
          />
        </div>
      );
    }

    if (pt.kind === "bool") {
      const checked = Boolean(val);
      return (
        <label
          key={schema.key}
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            fontSize: 11,
            color: "#94a3b8",
          }}
        >
          <span>{schema.label}</span>
          <input
            type="checkbox"
            checked={checked}
            onChange={(e) =>
              onUpdateParam(inst.instance_id, schema.key, e.target.checked)
            }
          />
        </label>
      );
    }

    return (
      <div key={schema.key} className="param-row">
        <div className="param-head">
          <span>{schema.label}</span>
        </div>
        <input
          type="text"
          className="text-input mono"
          placeholder={pt.placeholder}
          value={String(val ?? "")}
          onChange={(e) =>
            onUpdateParam(inst.instance_id, schema.key, e.target.value)
          }
        />
      </div>
    );
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="card">
        <div className="card-header">
          <span
            className="card-title"
            style={{ display: "flex", alignItems: "center", gap: 6 }}
          >
            <Layers size={14} color="#f59e0b" />
            Indicator Library ({catalog.length})
          </span>
          <span className="mono" style={{ fontSize: 11, color: "#94a3b8" }}>
            {activeIndicators.length} active
          </span>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ display: "flex", gap: 6 }}>
            <select
              className="select-input"
              style={{ flex: 1 }}
              value={selectedCategory}
              onChange={(e) => setSelectedCategory(e.target.value)}
            >
              <option value="ALL">All Categories ({catalog.length})</option>
              {categories.map((cat) => {
                const cnt = catalog.filter((c) => c.category === cat).length;
                return (
                  <option key={cat} value={cat}>
                    {cat} ({cnt})
                  </option>
                );
              })}
            </select>
          </div>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              position: "relative",
            }}
          >
            <Search
              size={12}
              color="#64748b"
              style={{ position: "absolute", left: 8, pointerEvents: "none" }}
            />
            <input
              type="text"
              className="text-input"
              style={{ paddingLeft: 26, width: "100%" }}
              placeholder="Filter (e.g. MACD, BBANDS, CDL, NATR, Kaufman)..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </div>

          <div style={{ display: "flex", gap: 6 }}>
            <select
              className="select-input"
              style={{ flex: 1 }}
              value={effectiveId}
              onChange={(e) => setSelectedId(e.target.value)}
            >
              {filteredCatalog.length === 0 ? (
                <option value="">No matching indicators</option>
              ) : (
                filteredCatalog.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name} ({c.placement === "price_overlay" ? "Overlay" : "Sub-Pane"})
                  </option>
                ))
              )}
            </select>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={!selectedEntry}
              onClick={() => selectedEntry && onAdd(selectedEntry)}
            >
              <Plus size={13} />
              Stack
            </button>
          </div>
        </div>

        {selectedEntry && (
          <div style={{ fontSize: 11, color: "#94a3b8", lineHeight: 1.4 }}>
            <span
              className="mono"
              style={{ color: "#f59e0b", marginRight: 6, fontSize: 10 }}
            >
              [{selectedEntry.category}]
            </span>
            {selectedEntry.description}
          </div>
        )}
      </div>

      {activeIndicators.length === 0 ? (
        <div
          className="card"
          style={{ color: "#64748b", textAlign: "center", padding: 18 }}
        >
          No indicators stacked yet. Browse all {catalog.length} native Rust &amp; TA-Lib indicators above (Overlap, Momentum, Volatility, Volume, Cycle, Pattern Recognition, and build-A-bot Lab Features).
        </div>
      ) : (
        activeIndicators.map((inst) => {
          const entry = catalog.find((c) => c.id === inst.indicator_id);
          if (!entry) return null;
          return (
            <div key={inst.instance_id} className="card">
              <div className="card-header">
                <div>
                  <div className="card-title">{entry.name}</div>
                  <div
                    className="mono"
                    style={{ fontSize: 10, color: "#64748b" }}
                  >
                    {entry.placement === "price_overlay"
                      ? "OVERLAY"
                      : "SUB-PANE"}{" "}
                    · {entry.category}
                  </div>
                </div>
                <div style={{ display: "flex", gap: 4 }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    title={inst.visible ? "Hide" : "Show"}
                    onClick={() => onToggleVisible(inst.instance_id)}
                  >
                    {inst.visible ? <Eye size={12} /> : <EyeOff size={12} />}
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    title="Remove"
                    onClick={() => onRemove(inst.instance_id)}
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              </div>

              {entry.param_schema.map((schema) =>
                renderParamControl(inst, schema),
              )}
            </div>
          );
        })
      )}
    </div>
  );
};
