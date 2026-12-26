"use client";

import { useState, useEffect, useMemo } from "react";
import { useAutoSage } from "@/lib/store";
import { BIReportCanvas } from "@/components/workspace/BIReportCanvas";
import {
  BarChart3, Loader2, Table, BarChart2,
  Grid3x3, Calendar, AlertCircle, PieChart, LayoutGrid,
} from "lucide-react";
import { toast } from "sonner";
import {
  LineChart, Line, BarChart, Bar, PieChart as RPieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer
} from "recharts";

const CHART_COLORS = [
  "#2563eb", // blue-600
  "#059669", // emerald-600
  "#d97706", // amber-600
  "#dc2626", // red-600
  "#7c3aed", // violet-600
  "#4f46e5", // indigo-600
  "#0ea5e9", // sky-500
  "#10b981", // emerald-500
];

export function DiscoverStage() {
  const { currentProjectId, projects, computeChart, completeStage } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);
  const [activeTab, setActiveTab] = useState<"bi" | "summary" | "numeric" | "categorical" | "correlations" | "missing" | "timeseries">("bi");

  if (!project || !project.profile) {
    return <div className="text-sm text-stone-500">Profile the dataset first.</div>;
  }

  return (
    <div className="space-y-4 max-w-7xl">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-indigo-600" />
            Data Intelligence & BI Studio
          </h2>
          <p className="text-sm text-stone-500 mt-0.5">Interactive cross-filtered PowerBI-style visuals, custom widgets, and automated EDA.</p>
        </div>
        <button
          onClick={() => completeStage("discover")}
          className="text-xs px-3 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800"
        >
          Continue to Train →
        </button>
      </div>

      {/* Tabs */}
      <div className="flex gap-1 border-b border-stone-200 overflow-x-auto">
        {[
          { id: "bi", label: "BI Report Studio", icon: LayoutGrid },
          { id: "summary", label: "Summary", icon: Table },
          { id: "numeric", label: "Distributions", icon: BarChart2 },
          { id: "categorical", label: "Categorical", icon: PieChart },
          { id: "correlations", label: "Correlations", icon: Grid3x3 },
          { id: "missing", label: "Missing Values", icon: AlertCircle },
          { id: "timeseries", label: "Time Series", icon: Calendar },
        ].map(t => {
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id as any)}
              className={`flex items-center gap-1.5 px-3 py-2 text-xs border-b-2 transition shrink-0 ${
                activeTab === t.id
                  ? "border-indigo-600 text-slate-900 font-semibold"
                  : "border-transparent text-stone-500 hover:text-stone-700"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {t.label}
            </button>
          );
        })}
      </div>

      {/* Tab content */}
      <div className="space-y-4">
        {activeTab === "bi" && <BIReportCanvas project={project} />}
        {activeTab === "summary" && <SummaryTab project={project} computeChart={computeChart} />}
        {activeTab === "numeric" && <NumericTab project={project} computeChart={computeChart} />}
        {activeTab === "categorical" && <CategoricalTab project={project} computeChart={computeChart} />}
        {activeTab === "correlations" && <CorrelationsTab project={project} computeChart={computeChart} />}
        {activeTab === "missing" && <MissingTab project={project} computeChart={computeChart} />}
        {activeTab === "timeseries" && <TimeSeriesTab project={project} computeChart={computeChart} />}
      </div>
    </div>
  );
}

// ============================================================
// SUMMARY TAB
// ============================================================

function SummaryTab({ project, computeChart }: any) {
  const [stats, setStats] = useState<any>(null);
  const [catStats, setCatStats] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const [s, c] = await Promise.all([
          computeChart("summary_stats", {}),
          computeChart("categorical_summary", {}),
        ]);
        if (!cancelled) {
          setStats(s);
          setCatStats(c);
        }
      } catch (e) {
        console.error(e);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [computeChart]);

  if (loading) return <Loading />;
  if (!stats || stats.error) return <ErrorBox msg={stats?.error || "Failed to load stats"} />;

  return (
    <div className="space-y-4">
      <div className="border border-stone-200 rounded-md overflow-hidden">
        <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
          <Table className="w-4 h-4 text-stone-500" />
          <span className="text-xs font-medium">Numeric Column Statistics ({stats.stats?.length || 0})</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-stone-200 text-stone-500 text-left">
                <th className="px-3 py-2 font-medium">Column</th>
                <th className="px-3 py-2 font-medium text-right">Count</th>
                <th className="px-3 py-2 font-medium text-right">Mean</th>
                <th className="px-3 py-2 font-medium text-right">Std</th>
                <th className="px-3 py-2 font-medium text-right">Min</th>
                <th className="px-3 py-2 font-medium text-right">25%</th>
                <th className="px-3 py-2 font-medium text-right">Median</th>
                <th className="px-3 py-2 font-medium text-right">75%</th>
                <th className="px-3 py-2 font-medium text-right">Max</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-100">
              {stats.stats?.map((s: any) => (
                <tr key={s.column} className="hover:bg-stone-50">
                  <td className="px-3 py-2 font-mono">{s.column}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{s.count}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{fmt(s.mean)}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{fmt(s.std)}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{fmt(s.min)}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{fmt(s.q25)}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{fmt(s.median)}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{fmt(s.q75)}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{fmt(s.max)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {catStats?.categorical && (
        <div className="border border-stone-200 rounded-md overflow-hidden">
          <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
            <PieChart className="w-4 h-4 text-stone-500" />
            <span className="text-xs font-medium">Categorical Summary ({catStats.categorical.length})</span>
          </div>
          <div className="divide-y divide-stone-100">
            {catStats.categorical.map((c: any) => (
              <div key={c.column} className="px-4 py-3">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-mono">{c.column}</span>
                  <span className="text-[10px] text-stone-400">{c.unique} unique values</span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {c.topValues.map((v: any, i: number) => (
                    <span key={i} className="text-[10px] px-2 py-0.5 bg-stone-100 rounded">
                      {v.value}: <span className="font-medium">{v.count}</span>
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================
// NUMERIC TAB
// ============================================================

function getRemainingColumns(cleaningSteps: any[] | undefined, profileColumns: any[]): string[] {
  const dropped = new Set(
    (cleaningSteps || [])
      .filter((s: any) => s.type === "drop_column" && s.column)
      .map((s: any) => s.column!)
  );
  return (profileColumns || [])
    .map((c: any) => c.name)
    .filter((name: string) => !dropped.has(name));
}

function NumericTab({ project, computeChart }: any) {
  const [selectedCol, setSelectedCol] = useState<string>("");
  const [chartData, setChartData] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const cleaningSteps = project?.cleaning?.steps;
  const profileColumns = project.profile.columns;
  const currentCols = useMemo(
    () => getRemainingColumns(cleaningSteps, profileColumns),
    [cleaningSteps, profileColumns]
  );

  // Filter profile columns by what actually exists in the current df
  const numericCols = useMemo(
    () =>
      profileColumns.filter(
        (c: any) =>
          (c.type === "integer" || c.type === "float") &&
          (currentCols.length === 0 || currentCols.includes(c.name))
      ),
    [profileColumns, currentCols]
  );

  const activeCol = numericCols.some((c: any) => c.name === selectedCol)
    ? selectedCol
    : (numericCols[0]?.name || "");

  useEffect(() => {
    if (!activeCol) return;
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const data = await computeChart("histogram", { column: activeCol });
        if (!cancelled) setChartData(data);
      } catch (e) {
        console.error(e);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [activeCol, computeChart]);

  // build histogram - either from pre-binned data (large datasets) or raw values (small)
  const histogramData = (() => {
    if (!chartData) return [];

    // Pre-binned path: bins and counts come from computeChart (numbers)
    if (chartData.preBinned && chartData.bins && chartData.counts) {
      const bins = chartData.bins as (number | string)[];
      const counts = chartData.counts as number[];
      const out: { bin: string; count: number }[] = [];
      for (let i = 0; i < counts.length; i++) {
        const lo = parseFloat(String(bins[i]));
        const hi = bins[i + 1] != null ? parseFloat(String(bins[i + 1])) : lo + (lo - parseFloat(String(bins[0] ?? 0)));
        out.push({
          bin: `${isNaN(lo) ? bins[i] : lo.toFixed(1)}`,
          count: counts[i],
        });
      }
      return out;
    }

    // Raw values path (small datasets): bin in JS
    if (!chartData.values || !chartData.values.length) return [];
    const values = chartData.values;
    // Use loop instead of Math.min(...values) to avoid "Maximum call stack size exceeded" on large arrays
    let min = values[0];
    let max = values[0];
    for (let i = 1; i < values.length; i++) {
      const v = values[i];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const nBins = 20;
    const binSize = (max - min) / nBins || 1;
    const bins = Array.from({ length: nBins }, (_, i) => ({
      bin: `${(min + i * binSize).toFixed(1)}`,
      count: 0,
    }));
    for (const v of values) {
      const idx = Math.min(nBins - 1, Math.floor((v - min) / binSize));
      bins[idx].count++;
    }
    return bins;
  })();

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <label className="text-xs text-stone-500">Column:</label>
        <select value={activeCol} onChange={e => setSelectedCol(e.target.value)} className="text-xs px-2 py-1 border border-stone-300 rounded">
          {numericCols.map((c: any) => (
            <option key={c.name} value={c.name}>{c.name}</option>
          ))}
        </select>
      </div>

      {loading ? <Loading /> : chartData?.error ? <ErrorBox msg={chartData.error} /> : (
        <div className="border border-stone-200 rounded-md p-4">
          <h3 className="text-xs font-medium mb-3">Distribution of {activeCol}</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={histogramData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <Bar dataKey="count" fill="#1f2937" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}

// ============================================================
// CATEGORICAL TAB
// ============================================================

function CategoricalTab({ project, computeChart }: any) {
  const [selectedCol, setSelectedCol] = useState<string>("");
  const [chartData, setChartData] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const cleaningSteps = project?.cleaning?.steps;
  const profileColumns = project.profile.columns;
  const currentCols = useMemo(
    () => getRemainingColumns(cleaningSteps, profileColumns),
    [cleaningSteps, profileColumns]
  );

  // Filter profile columns by what actually exists in the current df
  const catCols = useMemo(
    () =>
      profileColumns.filter(
        (c: any) =>
          (c.type === "categorical" || c.type === "boolean" || (c.uniqueCount != null && c.uniqueCount <= 25)) &&
          (currentCols.length === 0 || currentCols.includes(c.name))
      ),
    [profileColumns, currentCols]
  );

  const activeCol = catCols.some((c: any) => c.name === selectedCol)
    ? selectedCol
    : (catCols[0]?.name || "");

  useEffect(() => {
    if (!activeCol) return;
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const data = await computeChart("bar", { column: activeCol });
        if (!cancelled) setChartData(data);
      } catch (e) {
        console.error(e);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [activeCol, computeChart]);

  const pieData = (chartData?.labels || []).map((label: string, i: number) => ({
    name: label,
    value: chartData?.values?.[i] ?? 0,
  }));

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <label className="text-xs text-stone-500">Column:</label>
        <select value={activeCol} onChange={e => setSelectedCol(e.target.value)} className="text-xs px-2 py-1 border border-stone-300 rounded">
          {catCols.map((c: any) => (
            <option key={c.name} value={c.name}>{c.name}</option>
          ))}
        </select>
      </div>

      {loading ? <Loading /> : chartData?.error ? <ErrorBox msg={chartData.error} /> : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="border border-stone-200 rounded-md p-4">
            <h3 className="text-xs font-medium mb-3">Bar Chart — {activeCol}</h3>
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={pieData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11 }} />
                <Bar dataKey="value" fill="#1f2937" />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="border border-stone-200 rounded-md p-4">
            <h3 className="text-xs font-medium mb-3">Pie Chart — {activeCol}</h3>
            <ResponsiveContainer width="100%" height={250}>
              <RPieChart>
                <Pie data={pieData} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={80}>
                  {pieData.map((_: any, i: number) => (
                    <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip contentStyle={{ fontSize: 11 }} />
              </RPieChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================
// CORRELATIONS TAB
// ============================================================

function CorrelationsTab({ project, computeChart }: any) {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const d = await computeChart("correlation", {});
        if (!cancelled) setData(d);
      } catch (e) {
        console.error(e);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [computeChart]);

  if (loading) return <Loading />;
  if (!data || data.error) return <ErrorBox msg={data?.error || "No correlations available"} />;
  if (!data.columns || data.columns.length < 2) {
    return <div className="text-xs text-stone-400">Not enough numeric columns for correlation.</div>;
  }

  // render as heatmap using colored cells
  const matrix = data.matrix;
  const cols = data.columns;

  return (
    <div className="border border-stone-200 rounded-md p-4">
      <h3 className="text-xs font-medium mb-3">Correlation Matrix ({cols.length} numeric columns)</h3>
      <div className="overflow-auto">
        <table className="text-[10px]">
          <thead>
            <tr>
              <th className="p-1"></th>
              {cols.map((c: string) => (
                <th key={c} className="p-1 font-mono whitespace-nowrap" style={{ writingMode: "vertical-rl", transform: "rotate(180deg)", maxHeight: "120px" }}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row: number[], i: number) => (
              <tr key={i}>
                <td className="p-1 font-mono whitespace-nowrap text-right pr-2">{cols[i]}</td>
                {row.map((v: number, j: number) => (
                  <td
                    key={j}
                    className="p-1 text-center font-mono"
                    style={{
                      backgroundColor: corrColor(v),
                      color: Math.abs(v) > 0.5 ? "white" : "#374151",
                    }}
                    title={`${cols[i]} ↔ ${cols[j]}: ${v.toFixed(3)}`}
                  >
                    {v.toFixed(2)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-3 flex items-center gap-2 text-[10px] text-stone-500">
        <span>-1</span>
        <div className="h-2 flex-1 rounded" style={{ background: "linear-gradient(to right, #2563eb, #f3f4f6, #dc2626)" }} />
        <span>+1</span>
      </div>

      {/* Top correlations list */}
      <div className="mt-4">
        <h4 className="text-xs font-medium mb-2">Top Absolute Correlations</h4>
        <div className="space-y-1">
          {getTopCorrelations(cols, matrix).slice(0, 8).map((c, i) => (
            <div key={i} className="flex items-center gap-2 text-xs">
              <span className="font-mono">{c.x}</span>
              <span className="text-stone-400">↔</span>
              <span className="font-mono">{c.y}</span>
              <span className="ml-auto font-mono" style={{ color: c.value > 0 ? "#dc2626" : "#2563eb" }}>
                {c.value.toFixed(3)}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function corrColor(v: number): string {
  // -1 blue, 0 white, +1 red
  const intensity = Math.abs(v);
  if (v > 0) {
    return `rgba(220, 38, 38, ${intensity})`;
  } else {
    return `rgba(37, 99, 235, ${intensity})`;
  }
}

function getTopCorrelations(cols: string[], matrix: number[][]): Array<{ x: string; y: string; value: number }> {
  const pairs: Array<{ x: string; y: string; value: number }> = [];
  for (let i = 0; i < cols.length; i++) {
    for (let j = i + 1; j < cols.length; j++) {
      pairs.push({ x: cols[i], y: cols[j], value: matrix[i][j] });
    }
  }
  return pairs.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
}

// ============================================================
// MISSING VALUES TAB
// ============================================================

function MissingTab({ project, computeChart }: any) {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const d = await computeChart("missing", {});
        if (!cancelled) setData(d);
      } catch (e) {
        console.error(e);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [computeChart]);

  if (loading) return <Loading />;
  if (!data) return null;

  // computeChart("missing") returns [{name, missing, pct}] array
  const chartData = Array.isArray(data)
    ? data.map((c: any) => ({ column: c.name, missing: c.missing, pct: c.pct?.toFixed?.(1) ?? c.pct }))
    : (data.columns || []).map((c: string, i: number) => ({
        column: c,
        missing: data.values?.[i] ?? 0,
        pct: ((data.values?.[i] ?? 0) / (data.total || 1) * 100).toFixed(1),
      }));

  if (chartData.length === 0) {
    return (
      <div className="border border-stone-200 rounded-md p-6 text-center">
        <AlertCircle className="w-6 h-6 mx-auto text-emerald-500 mb-2" />
        <p className="text-sm text-stone-600">No missing values detected</p>
        <p className="text-xs text-stone-400 mt-1">Your dataset is fully populated.</p>
      </div>
    );
  }

  return (
    <div className="border border-stone-200 rounded-md p-4">
      <h3 className="text-xs font-medium mb-3">Missing Values by Column</h3>
      <ResponsiveContainer width="100%" height={300}>
        <BarChart data={chartData} layout="vertical">
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
          <XAxis type="number" tick={{ fontSize: 10 }} />
          <YAxis type="category" dataKey="column" tick={{ fontSize: 10 }} width={120} />
          <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: any, name: string) => [v, name === "missing" ? "Missing Count" : name]} />
          <Bar dataKey="missing" fill="#dc2626" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

// ============================================================
// TIME SERIES TAB
// ============================================================

function TimeSeriesTab({ project, computeChart }: any) {
  const [dateCol, setDateCol] = useState<string>("");
  const [valueCol, setValueCol] = useState<string>("");
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const cleaningSteps = project?.cleaning?.steps;
  const profileColumns = project.profile.columns;
  const detectedDateCols = project.profile.detectedDateTimeColumns;
  const currentCols = useMemo(
    () => getRemainingColumns(cleaningSteps, profileColumns),
    [cleaningSteps, profileColumns]
  );

  const dateCols = useMemo(
    () =>
      (detectedDateCols || []).filter(
        (c: string) => currentCols.length === 0 || currentCols.includes(c)
      ),
    [detectedDateCols, currentCols]
  );
  const numericCols = useMemo(
    () =>
      profileColumns.filter(
        (c: any) =>
          (c.type === "integer" || c.type === "float") &&
          (currentCols.length === 0 || currentCols.includes(c.name))
      ),
    [profileColumns, currentCols]
  );

  const activeDateCol = dateCols.includes(dateCol) ? dateCol : (dateCols[0] || "");
  const activeValueCol = numericCols.some((c: any) => c.name === valueCol)
    ? valueCol
    : (numericCols[0]?.name || "");

  useEffect(() => {
    if (!activeDateCol || !activeValueCol) return;
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const d = await computeChart("time_series", { dateColumn: activeDateCol, valueColumn: activeValueCol });
        if (!cancelled) setData(d);
      } catch (e) {
        console.error(e);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [activeDateCol, activeValueCol, computeChart]);

  if (dateCols.length === 0) {
    return (
      <div className="border border-stone-200 rounded-md p-6 text-center">
        <Calendar className="w-6 h-6 mx-auto text-stone-300 mb-2" />
        <p className="text-sm text-stone-600">No datetime columns detected</p>
        <p className="text-xs text-stone-400 mt-1">Time-series analysis requires at least one datetime column.</p>
      </div>
    );
  }

  const chartData = (data?.dates || []).map((d: string, i: number) => ({
    date: d,
    value: data?.values?.[i],
  }));

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-3">
        <div>
          <label className="text-[10px] text-stone-500 uppercase">Date column</label>
          <select value={activeDateCol} onChange={e => setDateCol(e.target.value)} className="block text-xs px-2 py-1 border border-stone-300 rounded">
            {dateCols.map((c: string) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div>
          <label className="text-[10px] text-stone-500 uppercase">Value column</label>
          <select value={activeValueCol} onChange={e => setValueCol(e.target.value)} className="block text-xs px-2 py-1 border border-stone-300 rounded">
            {numericCols.map((c: any) => <option key={c.name} value={c.name}>{c.name}</option>)}
          </select>
        </div>
      </div>

      {loading ? <Loading /> : data?.error ? <ErrorBox msg={data.error} /> : (
        <div className="border border-stone-200 rounded-md p-4">
          <h3 className="text-xs font-medium mb-3">{activeValueCol} over time (by {activeDateCol})</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis dataKey="date" tick={{ fontSize: 10 }} />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="value" stroke="#1f2937" strokeWidth={1.5} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}

// ============================================================
// HELPERS
// ============================================================

function Loading() {
  return (
    <div className="text-xs text-stone-400 flex items-center gap-2 py-8 justify-center">
      <Loader2 className="w-4 h-4 animate-spin" /> Computing…
    </div>
  );
}

function ErrorBox({ msg }: { msg: string }) {
  return (
    <div className="text-xs text-red-600 border border-red-200 bg-red-50 rounded p-3">
      <AlertCircle className="w-3.5 h-3.5 inline mr-1" />
      {msg}
    </div>
  );
}

function fmt(v: any): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (Math.abs(v) < 0.001 && v !== 0) return v.toExponential(2);
  if (Math.abs(v) > 1000) return v.toFixed(0);
  return v.toFixed(3);
}
