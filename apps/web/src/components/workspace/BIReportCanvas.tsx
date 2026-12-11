"use client";

import { useState, useEffect, useMemo } from "react";
import * as api from "@/lib/api";
import { useAutoSage } from "@/lib/store";
import type { Project, BIWidgetConfig } from "@/lib/types";
import {
  ResponsiveContainer, BarChart, Bar, LineChart, Line, PieChart, Pie, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip,
} from "recharts";
import {
  Plus, Save, Filter, X, Trash2, Settings2, Download, Loader2, BarChart3, Layers,
} from "lucide-react";
import { toast } from "sonner";

const ACCENT_PALETTES: Record<string, string[]> = {
  indigo: ["#4f46e5", "#6366f1", "#0ea5e9", "#10b981", "#f59e0b", "#64748b"],
  teal: ["#0d9488", "#14b8a6", "#2563eb", "#059669", "#d97706", "#475569"],
  emerald: ["#059669", "#10b981", "#0284c7", "#6366f1", "#d97706", "#64748b"],
  amber: ["#d97706", "#f59e0b", "#2563eb", "#059669", "#dc2626", "#475569"],
  slate: ["#0f172a", "#334155", "#4f46e5", "#0d9488", "#d97706", "#94a3b8"],
};

function buildDefaultWidgets(project: Project): BIWidgetConfig[] {
  const cols = project.profile?.columns || [];
  const catCols = cols.filter(c => (c.type === "categorical" || c.type === "boolean") && c.uniqueCount > 1 && c.uniqueCount <= 30);
  const numCols = cols.filter(c => (c.type === "integer" || c.type === "float") && c.role !== "id");
  const targetCol = project.profile?.detectedTargetColumn;
  const primaryNum = numCols.find(c => c.name === targetCol)?.name || numCols[0]?.name || "*";
  const primaryCat = catCols[0]?.name || cols[0]?.name;
  const secondaryCat = catCols[1]?.name || primaryCat;

  const widgets: BIWidgetConfig[] = [
    { id: "w-kpi-count", title: "Total Records", type: "kpi", measure: "*", agg: "count", limit: 1 },
  ];
  if (primaryNum !== "*") {
    widgets.push({
      id: "w-kpi-avg",
      title: `Avg ${primaryNum}`,
      type: "kpi",
      measure: primaryNum,
      agg: "avg",
      limit: 1,
    });
  }
  if (primaryCat) {
    widgets.push({
      id: "w-bar-main",
      title: primaryNum !== "*" ? `${primaryNum} (Avg) by ${primaryCat}` : `Count by ${primaryCat}`,
      type: "bar",
      dimension: primaryCat,
      measure: primaryNum,
      agg: primaryNum !== "*" ? "avg" : "count",
      limit: 12,
    });
  }
  if (secondaryCat) {
    widgets.push({
      id: "w-donut-share",
      title: `Share by ${secondaryCat}`,
      type: "donut",
      dimension: secondaryCat,
      measure: "*",
      agg: "count",
      limit: 8,
    });
  }
  if (primaryCat) {
    widgets.push({
      id: "w-table-summary",
      title: `Summary Matrix — ${primaryCat}`,
      type: "table",
      dimension: primaryCat,
      measure: primaryNum,
      agg: primaryNum !== "*" ? "avg" : "count",
      limit: 20,
    });
  }
  return widgets;
}

export function BIReportCanvas({ project }: { project: Project }) {
  const { backendDatasetIds, saveBIDashboard } = useAutoSage();
  const datasetId = project.activeDatasetId || backendDatasetIds[project.id] || project.source?.id;
  const existingDash = (project.biDashboards || [])[0];

  const [reportName, setReportName] = useState(existingDash?.name || `${project.name} Analytics`);
  const [accentKey, setAccentKey] = useState<string>(existingDash?.layout?.accentColor || "indigo");
  const [widgets, setWidgets] = useState<BIWidgetConfig[]>(() =>
    existingDash?.layout?.widgets?.length ? existingDash.layout.widgets : buildDefaultWidgets(project)
  );
  const [editingWidgetId, setEditingWidgetId] = useState<string | null>(null);
  const [crossFilters, setCrossFilters] = useState<Array<{ column: string; value: string }>>([]);
  const [slicerCol, setSlicerCol] = useState<string>("");
  const [slicerOptions, setSlicerOptions] = useState<Array<{ val: string; count: number }>>([]);
  const [saving, setSaving] = useState(false);

  const profileCols = useMemo(() => project.profile?.columns || [], [project.profile?.columns]);
  const catColumns = useMemo(
    () => profileCols.filter(c => c.type === "categorical" || c.type === "boolean" || (c.uniqueCount > 1 && c.uniqueCount <= 30)),
    [profileCols]
  );
  const numColumns = useMemo(
    () => profileCols.filter(c => c.type === "integer" || c.type === "float"),
    [profileCols]
  );

  const activeSlicerCol = slicerCol && catColumns.some(c => c.name === slicerCol)
    ? slicerCol
    : (catColumns[0]?.name || "");

  // Fetch distinct slicer values from DuckDB when slicer column changes
  useEffect(() => {
    if (!datasetId || !activeSlicerCol) return;
    let cancelled = false;
    api.runBIQuery(datasetId, {
      group_by: [activeSlicerCol],
      aggregations: [{ column: "*", func: "count", alias: "cnt" }],
      filters: [],
      order_by: "cnt",
      order_dir: "desc",
      limit: 15,
    })
      .then(res => {
        if (cancelled) return;
        setSlicerOptions(
          (res.rows || []).map(r => ({
            val: String(r[activeSlicerCol] ?? "(null)"),
            count: Number(r.cnt) || 0,
          }))
        );
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [datasetId, activeSlicerCol]);

  const toggleFilter = (column: string, value: string) => {
    setCrossFilters(prev => {
      const exists = prev.some(f => f.column === column && f.value === value);
      if (exists) return prev.filter(f => !(f.column === column && f.value === value));
      return [...prev.filter(f => f.column !== column), { column, value }];
    });
  };

  const apiFilters = useMemo(
    () => crossFilters.map(f => ({ column: f.column, op: "eq" as const, value: f.value })),
    [crossFilters]
  );

  const palette = ACCENT_PALETTES[accentKey] || ACCENT_PALETTES.indigo;
  const editingWidget = widgets.find(w => w.id === editingWidgetId) || null;

  const handleAddWidget = () => {
    const newId = `w-${Date.now()}`;
    const dim = catColumns[0]?.name || profileCols[0]?.name;
    const meas = numColumns[0]?.name || "*";
    const created: BIWidgetConfig = {
      id: newId,
      title: meas !== "*" && dim ? `${meas} by ${dim}` : "Custom Visual",
      type: "bar",
      dimension: dim,
      measure: meas,
      agg: meas !== "*" ? "avg" : "count",
      limit: 10,
    };
    setWidgets(prev => [...prev, created]);
    setEditingWidgetId(newId);
  };

  const handleSaveLayout = async () => {
    setSaving(true);
    try {
      await saveBIDashboard(reportName.trim() || "Executive Report", { widgets, accentColor: accentKey }, existingDash?.id);
      toast.success("BI dashboard layout saved to workspace DB");
    } catch (e: any) {
      toast.error(`Save failed: ${e?.message || e}`);
    } finally {
      setSaving(false);
    }
  };

  if (!datasetId) {
    return <div className="text-xs text-slate-500">Upload and profile a dataset to launch BI Report Studio.</div>;
  }

  return (
    <div className="space-y-4">
      {/* PowerBI Action Toolbar */}
      <div className="bi-card p-3 flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-2">
          <BarChart3 className="w-4 h-4 text-indigo-600" />
          <input
            type="text"
            value={reportName}
            onChange={e => setReportName(e.target.value)}
            className="text-xs font-semibold text-slate-900 border border-transparent hover:border-slate-300 focus:border-indigo-500 rounded px-1.5 py-1 bg-transparent focus:bg-white focus:outline-none"
          />
        </div>

        <div className="flex items-center gap-1.5 text-[11px] text-slate-500 ml-2">
          <span>Theme:</span>
          {Object.keys(ACCENT_PALETTES).map(k => (
            <button
              key={k}
              onClick={() => setAccentKey(k)}
              title={k}
              className={`w-4 h-4 rounded-full border-2 transition ${
                accentKey === k ? "border-slate-900 scale-110" : "border-white"
              }`}
              style={{ backgroundColor: ACCENT_PALETTES[k][0] }}
            />
          ))}
        </div>

        <div className="ml-auto flex items-center gap-2">
          {crossFilters.length > 0 && (
            <button
              onClick={() => setCrossFilters([])}
              className="text-[11px] px-2.5 py-1 rounded bg-amber-50 border border-amber-200 text-amber-800 flex items-center gap-1 hover:bg-amber-100"
            >
              <Filter className="w-3 h-3" />
              Clear {crossFilters.length} filter(s)
              <X className="w-3 h-3" />
            </button>
          )}
          <button
            onClick={handleAddWidget}
            className="text-xs px-2.5 py-1.5 border border-slate-300 bg-white rounded hover:bg-slate-50 flex items-center gap-1 font-medium"
          >
            <Plus className="w-3.5 h-3.5 text-indigo-600" /> Add Visual
          </button>
          <button
            onClick={handleSaveLayout}
            disabled={saving}
            className="text-xs px-3 py-1.5 bg-slate-900 text-white rounded hover:bg-slate-800 flex items-center gap-1.5 disabled:opacity-50"
          >
            {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
            Save Layout
          </button>
        </div>
      </div>

      {/* Interactive Slicer Strip */}
      {catColumns.length > 0 && (
        <div className="bi-card px-3 py-2.5 flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
            <Filter className="w-3.5 h-3.5 text-indigo-600" />
            <span className="font-medium">Slicer:</span>
            <select
              value={activeSlicerCol}
              onChange={e => setSlicerCol(e.target.value)}
              className="text-xs px-2 py-0.5 border border-slate-300 rounded bg-white font-mono"
            >
              {catColumns.map(c => <option key={c.name} value={c.name}>{c.name}</option>)}
            </select>
          </div>
          <div className="h-4 w-px bg-slate-200" />
          <div className="flex flex-wrap gap-1.5">
            {slicerOptions.map(opt => {
              const active = crossFilters.some(f => f.column === activeSlicerCol && f.value === opt.val);
              return (
                <button
                  key={opt.val}
                  onClick={() => toggleFilter(activeSlicerCol, opt.val)}
                  className={`text-[11px] px-2 py-0.5 rounded-full border transition ${
                    active
                      ? "bg-indigo-600 text-white border-indigo-600"
                      : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                  }`}
                >
                  {opt.val} <span className="opacity-70">({opt.count})</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Main Canvas + Visual Inspector Split */}
      <div className="flex flex-col lg:flex-row gap-4 items-start">
        <div className="flex-1 w-full grid grid-cols-1 md:grid-cols-2 gap-4">
          {widgets.map(w => (
            <BIWidgetCard
              key={w.id}
              widget={w}
              datasetId={datasetId}
              filters={apiFilters}
              palette={palette}
              isEditing={editingWidgetId === w.id}
              activeFilters={crossFilters}
              onSelectEdit={() => setEditingWidgetId(editingWidgetId === w.id ? null : w.id)}
              onDelete={() => {
                setWidgets(prev => prev.filter(x => x.id !== w.id));
                if (editingWidgetId === w.id) setEditingWidgetId(null);
              }}
              onCrossFilter={(col, val) => toggleFilter(col, val)}
            />
          ))}
        </div>

        {/* Field & Visualization Customizer Panel */}
        {editingWidget && (
          <div className="w-full lg:w-72 bi-card p-4 space-y-3 shrink-0 sticky top-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                <Settings2 className="w-3.5 h-3.5 text-indigo-600" />
                Customize Visual
              </div>
              <button onClick={() => setEditingWidgetId(null)} className="text-slate-400 hover:text-slate-700">
                <X className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="space-y-2.5 text-xs">
              <div>
                <label className="text-[10px] uppercase text-slate-500">Title</label>
                <input
                  type="text"
                  value={editingWidget.title}
                  onChange={e => setWidgets(prev => prev.map(x => x.id === editingWidget.id ? { ...x, title: e.target.value } : x))}
                  className="w-full px-2 py-1 border border-slate-300 rounded mt-0.5"
                />
              </div>
              <div>
                <label className="text-[10px] uppercase text-slate-500">Visual Type</label>
                <select
                  value={editingWidget.type}
                  onChange={e => setWidgets(prev => prev.map(x => x.id === editingWidget.id ? { ...x, type: e.target.value as any } : x))}
                  className="w-full px-2 py-1 border border-slate-300 rounded mt-0.5 bg-white"
                >
                  <option value="kpi">KPI Card</option>
                  <option value="bar">Clustered Bar Chart</option>
                  <option value="line">Line Trend</option>
                  <option value="donut">Donut Chart</option>
                  <option value="table">Summary Matrix Table</option>
                </select>
              </div>
              {editingWidget.type !== "kpi" && (
                <div>
                  <label className="text-[10px] uppercase text-slate-500">Dimension (Axis / Group By)</label>
                  <select
                    value={editingWidget.dimension || ""}
                    onChange={e => setWidgets(prev => prev.map(x => x.id === editingWidget.id ? { ...x, dimension: e.target.value } : x))}
                    className="w-full px-2 py-1 border border-slate-300 rounded mt-0.5 bg-white font-mono"
                  >
                    {profileCols.map(c => <option key={c.name} value={c.name}>{c.name}</option>)}
                  </select>
                </div>
              )}
              <div>
                <label className="text-[10px] uppercase text-slate-500">Measure (Values)</label>
                <select
                  value={editingWidget.measure || "*"}
                  onChange={e => setWidgets(prev => prev.map(x => x.id === editingWidget.id ? { ...x, measure: e.target.value } : x))}
                  className="w-full px-2 py-1 border border-slate-300 rounded mt-0.5 bg-white font-mono"
                >
                  <option value="*">* (Row Count)</option>
                  {numColumns.map(c => <option key={c.name} value={c.name}>{c.name}</option>)}
                </select>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-[10px] uppercase text-slate-500">Aggregation</label>
                  <select
                    value={editingWidget.agg}
                    onChange={e => setWidgets(prev => prev.map(x => x.id === editingWidget.id ? { ...x, agg: e.target.value as any } : x))}
                    className="w-full px-2 py-1 border border-slate-300 rounded mt-0.5 bg-white uppercase"
                  >
                    <option value="count">COUNT</option>
                    <option value="avg">AVG</option>
                    <option value="sum">SUM</option>
                    <option value="min">MIN</option>
                    <option value="max">MAX</option>
                  </select>
                </div>
                <div>
                  <label className="text-[10px] uppercase text-slate-500">Top N</label>
                  <input
                    type="number"
                    min={1}
                    max={100}
                    value={editingWidget.limit || 10}
                    onChange={e => setWidgets(prev => prev.map(x => x.id === editingWidget.id ? { ...x, limit: Number(e.target.value) || 10 } : x))}
                    className="w-full px-2 py-1 border border-slate-300 rounded mt-0.5"
                  />
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function BIWidgetCard({
  widget,
  datasetId,
  filters,
  palette,
  isEditing,
  activeFilters,
  onSelectEdit,
  onDelete,
  onCrossFilter,
}: {
  widget: BIWidgetConfig;
  datasetId: string;
  filters: Array<{ column: string; op: "eq"; value: string }>;
  palette: string[];
  isEditing: boolean;
  activeFilters: Array<{ column: string; value: string }>;
  onSelectEdit: () => void;
  onDelete: () => void;
  onCrossFilter: (col: string, val: string) => void;
}) {
  const [data, setData] = useState<{ columns: string[]; rows: Record<string, any>[]; filteredRows: number } | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  const measureCol = widget.measure || "*";
  const effectiveAgg = measureCol === "*" ? "count" : widget.agg;
  const metricAlias = "metric_value";

  useEffect(() => {
    let cancelled = false;
    api.runBIQuery(datasetId, {
      group_by: widget.type !== "kpi" && widget.dimension ? [widget.dimension] : [],
      aggregations: [{ column: measureCol, func: effectiveAgg, alias: metricAlias }],
      filters,
      order_by: metricAlias,
      order_dir: "desc",
      limit: widget.type === "kpi" ? 1 : (widget.limit || 12),
    })
      .then(res => {
        if (!cancelled) {
          setData(res);
          setErr(null);
          setLoading(false);
        }
      })
      .catch(e => {
        if (!cancelled) {
          setErr(e?.message || "Query error");
          setLoading(false);
        }
      });
    return () => { cancelled = true; };
  }, [datasetId, widget.type, widget.dimension, measureCol, effectiveAgg, widget.limit, filters]);

  const exportCsv = () => {
    if (!data?.rows?.length) return;
    const cols = data.columns;
    const lines = [cols.join(","), ...data.rows.map(r => cols.map(c => JSON.stringify(r[c] ?? "")).join(","))];
    const blob = new Blob([lines.join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${widget.title.toLowerCase().replace(/\s+/g, "_")}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const rows = data?.rows || [];
  const dimKey = widget.dimension || "";

  return (
    <div className={`bi-card p-4 flex flex-col ${widget.type === "table" ? "md:col-span-2" : ""} ${
      isEditing ? "ring-2 ring-indigo-500 border-indigo-500" : ""
    }`}>
      <div className="flex items-center gap-2 mb-3">
        <Layers className="w-3.5 h-3.5 text-slate-400" />
        <h4 className="text-xs font-semibold text-slate-800 truncate">{widget.title}</h4>
        <div className="ml-auto flex items-center gap-1">
          {data?.rows?.length ? (
            <button onClick={exportCsv} title="Export CSV" className="p-1 text-slate-400 hover:text-slate-700 rounded">
              <Download className="w-3 h-3" />
            </button>
          ) : null}
          <button onClick={onSelectEdit} title="Configure Visual" className="p-1 text-slate-400 hover:text-indigo-600 rounded">
            <Settings2 className="w-3 h-3" />
          </button>
          <button onClick={onDelete} title="Remove Visual" className="p-1 text-slate-400 hover:text-red-600 rounded">
            <Trash2 className="w-3 h-3" />
          </button>
        </div>
      </div>

      {loading ? (
        <div className="py-10 flex items-center justify-center text-xs text-slate-400 gap-2">
          <Loader2 className="w-3.5 h-3.5 animate-spin" /> Querying DuckDB…
        </div>
      ) : err ? (
        <div className="text-xs text-red-600 bg-red-50 border border-red-200 rounded p-2">{err}</div>
      ) : widget.type === "kpi" ? (
        <div className="py-2">
          <div className="text-3xl font-bold text-slate-900 bi-kpi-value" style={{ color: palette[0] }}>
            {typeof rows[0]?.[metricAlias] === "number"
              ? rows[0][metricAlias] > 100
                ? Math.round(rows[0][metricAlias]).toLocaleString()
                : Number(rows[0][metricAlias]).toFixed(2)
              : "—"}
          </div>
          <p className="text-[11px] text-slate-500 mt-1">
            {effectiveAgg.toUpperCase()}({measureCol}) · {data?.filteredRows ?? 0} matching rows
          </p>
        </div>
      ) : widget.type === "bar" && dimKey ? (
        <ResponsiveContainer width="100%" height={230}>
          <BarChart data={rows}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey={dimKey} tick={{ fontSize: 10 }} />
            <YAxis tick={{ fontSize: 10 }} />
            <Tooltip contentStyle={{ fontSize: 11 }} />
            <Bar
              dataKey={metricAlias}
              radius={[4, 4, 0, 0]}
              cursor="pointer"
              onClick={(entry: any) => {
                const val = entry?.[dimKey];
                if (val !== undefined) onCrossFilter(dimKey, String(val));
              }}
            >
              {rows.map((r, i) => {
                const isSelected = activeFilters.some(f => f.column === dimKey && f.value === String(r[dimKey]));
                return (
                  <Cell
                    key={i}
                    fill={palette[0]}
                    fillOpacity={activeFilters.some(f => f.column === dimKey) && !isSelected ? 0.35 : 1}
                  />
                );
              })}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      ) : widget.type === "line" && dimKey ? (
        <ResponsiveContainer width="100%" height={230}>
          <LineChart data={rows}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey={dimKey} tick={{ fontSize: 10 }} />
            <YAxis tick={{ fontSize: 10 }} />
            <Tooltip contentStyle={{ fontSize: 11 }} />
            <Line type="monotone" dataKey={metricAlias} stroke={palette[0]} strokeWidth={2} dot={{ r: 3 }} />
          </LineChart>
        </ResponsiveContainer>
      ) : widget.type === "donut" && dimKey ? (
        <ResponsiveContainer width="100%" height={230}>
          <PieChart>
            <Pie
              data={rows}
              dataKey={metricAlias}
              nameKey={dimKey}
              cx="50%"
              cy="50%"
              innerRadius={48}
              outerRadius={82}
              cursor="pointer"
              onClick={(entry: any) => {
                const val = entry?.[dimKey];
                if (val !== undefined) onCrossFilter(dimKey, String(val));
              }}
            >
              {rows.map((_, i) => (
                <Cell key={i} fill={palette[i % palette.length]} />
              ))}
            </Pie>
            <Tooltip contentStyle={{ fontSize: 11 }} />
          </PieChart>
        </ResponsiveContainer>
      ) : (
        <div className="overflow-x-auto max-h-64">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 text-left">
                {dimKey && <th className="py-1.5 px-2 font-medium">{dimKey}</th>}
                <th className="py-1.5 px-2 font-medium text-right">{effectiveAgg.toUpperCase()}({measureCol})</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rows.map((r, i) => (
                <tr
                  key={i}
                  onClick={() => dimKey && onCrossFilter(dimKey, String(r[dimKey]))}
                  className="hover:bg-slate-50 cursor-pointer"
                >
                  {dimKey && <td className="py-1.5 px-2 font-mono">{String(r[dimKey])}</td>}
                  <td className="py-1.5 px-2 text-right font-mono tabular-nums">
                    {typeof r[metricAlias] === "number" ? Number(r[metricAlias]).toFixed(3) : String(r[metricAlias] ?? "—")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
