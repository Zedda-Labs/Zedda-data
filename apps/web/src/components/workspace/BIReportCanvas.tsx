"use client";

import { useId, useState, useEffect, useMemo, useRef } from "react";
import * as api from "@/lib/api";
import { useAutoSage } from "@/lib/store";
import type { Project, BIDashboardConfig, BIReportPage, BIWidgetConfig } from "@/lib/types";
import {
  ResponsiveContainer, BarChart, Bar, LineChart, Line, PieChart, Pie, Cell,
  AreaChart, Area, ScatterChart, Scatter, LabelList, Legend,
  XAxis, YAxis, CartesianGrid, Tooltip,
} from "recharts";
import {
  Plus, Save, Filter, X, Trash2, Settings2, Download, Loader2, Layers, Eye, Pencil,
} from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ReportGrid, visualHeight, visualWidth } from "./ReportGrid";
import { buildWidgetQuery, isDateDimension, widgetNumberFormat, type BIQuery } from "@/lib/bi-widget-query";
import { csvFile, fileName } from "@/lib/report-export";
import { ReportExportDialog } from "./ReportExportDialog";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";

type Selection = { column: string; value: string | null };
type QueryFilters = Parameters<typeof api.runBIQuery>[1]["filters"];
const CONTROL = "mt-1 block h-9 w-full rounded-md border border-input bg-card px-2 text-sm";
const labelValue = (value: string | null) => value ?? "(Blank)";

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
  const [selection, setSelection] = useState<{ id: string | null; revision: number }>();
  const dashboard = selection
    ? project.biDashboards?.find(item => item.id === selection.id)
    : project.biDashboards?.[0];
  return (
    <ReportEditor key={selection?.revision ?? 0} project={project} dashboard={dashboard}
      onOpenReport={id => setSelection(previous => ({ id, revision: (previous?.revision ?? 0) + 1 }))} />
  );
}

function editorSnapshot(name: string, accentColor: string, pages: BIReportPage[]) {
  return JSON.stringify({ name, accentColor, pages });
}

function newReportItemId() {
  return globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function ReportEditor({ project, dashboard, onOpenReport }: {
  project: Project;
  dashboard?: BIDashboardConfig;
  onOpenReport: (id: string | null) => void;
}) {
  const { backendDatasetIds, saveBIDashboard, deleteBIDashboard } = useAutoSage();
  const datasetId = project.activeDatasetId || backendDatasetIds[project.id] || project.source?.id;
  const [reportId, setReportId] = useState(dashboard?.id);
  const [reportName, setReportName] = useState(dashboard?.name || `${project.name} Analytics`);
  const [accentKey, setAccentKey] = useState(dashboard?.layout?.accentColor || "indigo");
  const [pages, setPages] = useState<BIReportPage[]>(() =>
    dashboard?.layout?.pages?.length ? dashboard.layout.pages : [{
      id: "overview", name: "Overview", widgets: dashboard?.layout?.widgets ?? buildDefaultWidgets(project),
    }]
  );
  const [pageId, setPageId] = useState(pages[0].id);
  const [preview, setPreview] = useState(false);
  const [savedSnapshot, setSavedSnapshot] = useState(() => dashboard ? editorSnapshot(reportName, accentKey, pages) : "");
  const snapshot = editorSnapshot(reportName, accentKey, pages);
  const initialSnapshot = useRef(snapshot);
  const dirty = snapshot !== (savedSnapshot || initialSnapshot.current);
  const page = pages.find(item => item.id === pageId) ?? pages[0];
  const widgets = page.widgets;
  const [editingWidgetId, setEditingWidgetId] = useState<string | null>(null);
  const settingsRef = useRef<HTMLElement>(null);
  const [crossFilters, setCrossFilters] = useState<Selection[]>([]);
  const [slicerCol, setSlicerCol] = useState<string>("");
  const [slicerResult, setSlicerResult] = useState<{
    datasetId: string;
    column: string;
    attempt: number;
    options?: Array<{ val: string | null; count: number }>;
  }>();
  const [saving, setSaving] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [saveError, setSaveError] = useState<string>();

  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => { event.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  useEffect(() => {
    if (editingWidgetId && window.matchMedia("(max-width: 1023px)").matches) {
      settingsRef.current?.scrollIntoView({ block: "nearest" });
    }
  }, [editingWidgetId]);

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
  const [slicerAttempt, setSlicerAttempt] = useState(0);
  const currentSlicer = slicerResult?.datasetId === datasetId && slicerResult?.column === activeSlicerCol && slicerResult.attempt === slicerAttempt
    ? slicerResult : undefined;

  // Fetch distinct slicer values from DuckDB when slicer column changes
  useEffect(() => {
    if (!datasetId || !activeSlicerCol) return;
    const controller = new AbortController();
    const { signal } = controller;
    api.runBIQuery(datasetId, {
      group_by: [activeSlicerCol],
      aggregations: [{ column: "*", func: "count", alias: "cnt" }],
      filters: [],
      order_by: "cnt",
      order_dir: "desc",
      limit: 15,
      preserve_null_groups: true,
    }, signal)
      .then(res => {
        if (signal.aborted) return;
        setSlicerResult({ datasetId, column: activeSlicerCol, attempt: slicerAttempt,
          options: res.rows.map(r => ({
            val: r[activeSlicerCol] == null ? null : String(r[activeSlicerCol]),
            count: Number(r.cnt) || 0,
          })),
        });
      })
      .catch(() => {
        if (!signal.aborted) setSlicerResult({ datasetId, column: activeSlicerCol, attempt: slicerAttempt });
      });
    return () => controller.abort();
  }, [datasetId, activeSlicerCol, slicerAttempt]);

  const toggleFilter = (column: string, value: string | null) => {
    setCrossFilters(prev => {
      const exists = prev.some(f => f.column === column && f.value === value);
      if (exists) return prev.filter(f => !(f.column === column && f.value === value));
      return [...prev, { column, value }];
    });
  };

  const apiFilters = useMemo<QueryFilters>(() => {
    const selections = new Map<string, Selection["value"][]>();
    for (const { column, value } of crossFilters) {
      const values = selections.get(column) ?? [];
      values.push(value);
      selections.set(column, values);
    }
    return [...selections].map(([column, values]) => values.length === 1
      ? { column, op: "eq", value: values[0] }
      : { column, op: "in", value: values });
  }, [crossFilters]);

  const palette = ACCENT_PALETTES[accentKey] || ACCENT_PALETTES.indigo;
  const editingWidget = widgets.find(w => w.id === editingWidgetId) || null;

  function updateWidget(changes: Partial<BIWidgetConfig>) {
    setWidgets(previous => previous.map(widget => widget.id === editingWidgetId ? { ...widget, ...changes } : widget));
  }

  function setWidgets(update: (current: BIWidgetConfig[]) => BIWidgetConfig[]) {
    setPages(previous => previous.map(item => item.id === page.id ? { ...item, widgets: update(item.widgets) } : item));
  }

  function openPage(id: string) {
    setPageId(id);
    setEditingWidgetId(null);
  }

  function addPage() {
    const id = newReportItemId();
    const names = new Set(pages.map(item => item.name));
    let number = pages.length + 1;
    while (names.has(`Page ${number}`)) number++;
    setPages(previous => [...previous, { id, name: `Page ${number}`, widgets: [] }]);
    openPage(id);
  }

  function removePage() {
    if (pages.length === 1 || !window.confirm(`Remove “${page.name}” and its visuals from this report?`)) return;
    const index = pages.findIndex(item => item.id === page.id);
    setPages(previous => previous.filter(item => item.id !== page.id));
    openPage((pages[index - 1] ?? pages[index + 1]).id);
  }

  function switchReport(id: string | null) {
    if (!dirty || window.confirm("Discard unsaved report changes?")) {
      onOpenReport(id);
    }
  }

  const handleAddWidget = () => {
    const newId = newReportItemId();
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
    setSaveError(undefined);
    setSaving(true);
    try {
      const name = reportName.trim() || "Untitled report";
      const savedPages = pages.map((item, index) => ({ ...item, name: item.name.trim() || `Page ${index + 1}` }));
      const saved = await saveBIDashboard(name, {
        ...dashboard?.layout,
        widgets: savedPages[0].widgets,
        pages: savedPages,
        accentColor: accentKey,
      }, reportId, dashboard?.description);
      setReportId(saved.id);
      setSavedSnapshot(editorSnapshot(name, accentKey, savedPages));
      setReportName(current => current === reportName ? name : current);
      setPages(current => current === pages ? savedPages : current);
      toast.success("Dashboard layout saved");
    } catch (e) {
      setSaveError(e instanceof Error ? e.message : "Could not save dashboard layout.");
    } finally {
      setSaving(false);
    }
  };

  if (!datasetId) {
    return (
      <section aria-label="Report Studio" className="bi-card space-y-2 p-5">
        <h2 className="font-semibold">Connect a dataset to start a report</h2>
        <p className="text-sm text-muted-foreground">Use the Source stage to upload a file or connect a database, then profile the dataset.</p>
      </section>
    );
  }

  return (
    <section aria-label="Report Studio" className="min-w-0 space-y-3">
      <header className="bi-card space-y-3 px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0 basis-full lg:flex-1">
            {preview ? (
              <h2 className="break-words text-lg font-semibold">{reportName || "Untitled report"}</h2>
            ) : (
              <Input aria-label="Report name" value={reportName} maxLength={200}
                onChange={event => setReportName(event.target.value)}
                className="max-w-md border-transparent px-1 text-base font-semibold shadow-none hover:border-input" />
            )}
            <p role="status" className="px-1 text-xs text-muted-foreground">
              {saving ? "Saving…" : dirty ? "Unsaved changes" : reportId ? "Saved" : "Draft"}
            </p>
          </div>
          <div aria-label="Report actions" role="group" className="flex flex-wrap items-center gap-2">
            <ReportExportDialog name={reportName.trim() || "Untitled report"} datasetId={datasetId}
              pages={pages} pageId={page.id} color={palette[0]} profile={project.profile} filters={apiFilters} />
            {crossFilters.length > 0 && (
              <Button size="sm" variant="outline" onClick={() => setCrossFilters([])}>
                Clear {crossFilters.length} {crossFilters.length === 1 ? "filter" : "filters"}
              </Button>
            )}
            <Button size="sm" variant="outline" className="touch-manipulation" onClick={() => setPreview(value => !value)}>
              {preview ? <Pencil /> : <Eye />}{preview ? "Back to editing" : "Preview"}
            </Button>
            {!preview && (
              <>
                <Button size="sm" variant="outline" onClick={handleAddWidget}><Plus />Add Visual</Button>
                <Button size="sm" disabled={saving || (Boolean(reportId) && !dirty)} onClick={() => void handleSaveLayout()}>
                  {saving ? <Loader2 className="motion-safe:animate-spin" /> : <Save />}
                  {saving ? "Saving…" : "Save Layout"}
                </Button>
              </>
            )}
          </div>
        </div>
        {saveError && (
          <div role="alert" className="rounded-md border border-destructive/25 bg-destructive/5 px-3 py-2 text-sm">
            <p className="font-medium text-destructive">Could not save the report</p>
            <p className="mt-0.5 break-words text-muted-foreground">{saveError} Your edits are still open.</p>
          </div>
        )}
        {!preview && (
          <div className="flex flex-wrap items-center gap-3 border-t pt-3">
            <label className="flex max-w-full items-center gap-2 text-xs font-medium text-muted-foreground">
              Report
              <select aria-label="Report" value={reportId ?? ""} disabled={saving}
                onChange={event => switchReport(event.target.value || null)}
                className="h-8 min-w-0 max-w-56 rounded-md border border-input bg-card px-2 text-sm text-foreground">
                <option value="" disabled={Boolean(reportId)}>Unsaved report</option>
                {reportId && !project.biDashboards?.some(item => item.id === reportId) && <option value={reportId}>{reportName}</option>}
                {project.biDashboards?.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
            </label>
            <Button size="sm" variant="ghost" disabled={saving || deleting} onClick={() => switchReport(null)}><Plus />New report</Button>
            {reportId && (
              <AlertDialog>
                <AlertDialogTrigger asChild>
                  <Button size="sm" variant="ghost" disabled={saving || deleting} className="text-destructive hover:text-destructive">
                    <Trash2 /> Delete report
                  </Button>
                </AlertDialogTrigger>
                <AlertDialogContent>
                  <AlertDialogHeader>
                    <AlertDialogTitle>Delete “{reportName || "this report"}”?</AlertDialogTitle>
                    <AlertDialogDescription>
                      This permanently removes the saved BI report from the project.
                    </AlertDialogDescription>
                  </AlertDialogHeader>
                  <AlertDialogFooter>
                    <AlertDialogCancel>Cancel</AlertDialogCancel>
                    <AlertDialogAction
                      onClick={async () => {
                        setDeleting(true);
                        try {
                          await deleteBIDashboard(reportId);
                          toast.success("Report deleted");
                          onOpenReport(null);
                        } catch (e: any) {
                          toast.error(e?.message || "Failed to delete report");
                        } finally {
                          setDeleting(false);
                        }
                      }}
                    >
                      Delete report
                    </AlertDialogAction>
                  </AlertDialogFooter>
                </AlertDialogContent>
              </AlertDialog>
            )}
            <div className="flex items-center gap-1.5 sm:ml-auto">
              <span className="mr-1 text-xs font-medium text-muted-foreground">Theme</span>
              {Object.entries(ACCENT_PALETTES).map(([key, colors]) => (
                <button key={key} type="button" onClick={() => setAccentKey(key)}
                  title={key} aria-label={`Theme ${key}`} aria-pressed={accentKey === key}
                  className={`size-6 rounded-full border-2 border-card ${accentKey === key ? "ring-1 ring-primary" : ""}`}
                  style={{ backgroundColor: colors[0] }} />
              ))}
            </div>
          </div>
        )}
      </header>
      <div className="bi-card flex flex-wrap items-center gap-2 px-3 py-2">
        <nav aria-label="Report pages" className="flex min-w-0 max-w-full items-center gap-1 overflow-x-auto p-1">
          {pages.map(item => (
            <Button key={item.id} size="sm" className="touch-manipulation" variant={item.id === page.id ? "secondary" : "ghost"}
              aria-current={item.id === page.id ? "page" : undefined} onClick={() => openPage(item.id)}>
              <span className="max-w-40 truncate">{item.name || "Untitled page"}</span>
            </Button>
          ))}
        </nav>
        {!preview && (
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <Button size="sm" variant="ghost" onClick={addPage}><Plus />Add page</Button>
            <Input aria-label="Page name" maxLength={80} value={page.name} className="h-8 w-32"
              onChange={event => {
                const name = event.target.value;
                setPages(previous => previous.map(item => item.id === page.id ? { ...item, name } : item));
              }} />
            {pages.length > 1 && (
              <Button size="icon" variant="ghost" className="size-8" aria-label="Remove current page" title="Remove current page" onClick={removePage}><Trash2 /></Button>
            )}
          </div>
        )}
      </div>
      {crossFilters.length > 0 && (
        <div aria-label="Applied chart filters" className="flex flex-wrap gap-2">
          {crossFilters.map(({ column, value }) => (
            <Button key={JSON.stringify([column, value])} size="sm" variant="secondary"
              aria-label={`Remove filter ${column}: ${labelValue(value)}`} onClick={() => toggleFilter(column, value)}>
              <span className="max-w-48 truncate">{column} · {labelValue(value)}</span><X />
            </Button>
          ))}
        </div>
      )}

      {/* Interactive Slicer Strip */}
      {catColumns.length > 0 && (
        <div className="bi-card px-3 py-2.5 flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
            <Filter className="w-3.5 h-3.5 text-primary" />
            <span className="font-medium">Slicer:</span>
            <select
              aria-label="Slicer field"
              value={activeSlicerCol}
              onChange={e => setSlicerCol(e.target.value)}
              className="min-h-8 max-w-40 rounded border border-input bg-card px-2 text-xs text-foreground"
            >
              {catColumns.map(c => <option key={c.name} value={c.name}>{c.name}</option>)}
            </select>
          </div>
          <div className="h-4 w-px bg-border" />
          <div className="flex flex-wrap gap-1.5">
            {!currentSlicer && <span role="status" className="text-xs text-muted-foreground">Loading filter values…</span>}
            {currentSlicer && !currentSlicer.options && (
              <div className="flex items-center gap-2 text-xs">
                <span role="alert" className="text-muted-foreground">Filter values unavailable</span>
                <Button size="sm" variant="outline" onClick={() => setSlicerAttempt(value => value + 1)}>Retry filters</Button>
              </div>
            )}
            {currentSlicer?.options?.map(opt => {
              const active = crossFilters.some(f => f.column === activeSlicerCol && f.value === opt.val);
              return (
                <button
                  key={JSON.stringify(opt.val)}
                  onClick={() => toggleFilter(activeSlicerCol, opt.val)}
                  aria-pressed={active}
                  className={`min-h-8 rounded-full border px-2.5 text-xs transition ${
                    active
                      ? "bg-primary text-primary-foreground border-primary/40"
                      : "bg-muted text-foreground border-border hover:bg-muted"
                  }`}
                >
                  {labelValue(opt.val)} <span className="opacity-70">({opt.count})</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Main Canvas + Visual Inspector Split */}
      <div className="flex flex-col lg:flex-row gap-4 items-start">
        {widgets.length ? (
          <ReportGrid key={page.id} widgets={widgets} preview={preview}
            onMove={(id, target) => setWidgets(previous => {
              const index = previous.findIndex(item => item.id === id);
              const targetIndex = previous.findIndex(item => item.id === target);
              if (index < 0 || targetIndex < 0 || index === targetIndex) return previous;
              const reordered = [...previous];
              const [moved] = reordered.splice(index, 1);
              reordered.splice(targetIndex, 0, moved);
              return reordered;
            })}
            onResize={(id, size) => setWidgets(previous => previous.map(item => item.id === id ? { ...item, ...size } : item))}
            renderVisual={w => (
            <BIWidgetCard
              widget={w}
              preview={preview}
              datasetId={datasetId}
              filters={apiFilters}
              palette={palette}
              isEditing={!preview && editingWidgetId === w.id}
              activeFilters={crossFilters}
              isDateDimension={isDateDimension(project.profile, w.dimension)}
              onSelectEdit={() => setEditingWidgetId(editingWidgetId === w.id ? null : w.id)}
              onDelete={() => {
                setWidgets(prev => prev.filter(x => x.id !== w.id));
                if (editingWidgetId === w.id) setEditingWidgetId(null);
              }}
              onCrossFilter={(col, val) => toggleFilter(col, val)}
            />
            )}
          />
        ) : (
          <div className="bi-card flex w-full flex-1 flex-col items-center gap-3 px-4 py-10 text-sm text-muted-foreground">
            <p>This page has no visuals.</p>
            {!preview && <Button size="sm" variant="outline" onClick={handleAddWidget}><Plus />Add first visual</Button>}
          </div>
        )}

        {/* Field & Visualization Customizer Panel */}
        {editingWidget && !preview && (
          <aside ref={settingsRef} aria-label="Visual settings" className="bi-card order-first w-full shrink-0 space-y-3 p-4 lg:sticky lg:top-4 lg:order-none lg:w-72">
            <div className="flex items-center justify-between border-b pb-2">
              <h3 className="text-sm font-semibold">Customize visual</h3>
              <Button type="button" size="icon" variant="ghost" className="size-8" aria-label="Close visual settings" onClick={() => setEditingWidgetId(null)}><X /></Button>
            </div>
            <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-1">
              <label>Title
                <Input className="mt-1" value={editingWidget.title} onChange={e => updateWidget({ title: e.target.value })} />
              </label>
              <label>Visual type
                <select className={CONTROL} value={editingWidget.type} onChange={e => {
                  const type = e.target.value as BIWidgetConfig["type"];
                  const fields = type === "scatter" ? numColumns : profileCols;
                  const dimension = fields.some(c => c.name === editingWidget.dimension)
                    ? editingWidget.dimension
                    : (type === "line" || type === "area" ? fields.find(c => c.type === "datetime")?.name : undefined) ?? fields[0]?.name;
                  updateWidget({ type, dimension });
                }}>
                  <option value="kpi">KPI Card</option>
                  <option value="bar">Bar Chart</option>
                  <option value="line">Line Trend</option>
                  <option value="area">Area Trend</option>
                  <option value="donut">Donut Chart</option>
                  <option value="scatter">Scatter Plot</option>
                  <option value="table">Summary Table</option>
                </select>
              </label>
              {editingWidget.type !== "kpi" && (
                <label>Dimension
                  <select aria-label="Dimension" className={CONTROL} value={editingWidget.dimension || ""} onChange={e => updateWidget({ dimension: e.target.value || undefined })}>
                    <option value="">Select a field</option>
                    {(editingWidget.type === "scatter" ? numColumns : profileCols).map(c => <option key={c.name} value={c.name}>{c.name}</option>)}
                  </select>
                </label>
              )}
              <label>Measure
                <select className={CONTROL} value={editingWidget.measure || "*"} onChange={e => updateWidget({ measure: e.target.value })}>
                  <option value="*">Row count</option>
                  {numColumns.map(c => <option key={c.name} value={c.name}>{c.name}</option>)}
                </select>
              </label>
              <label>Aggregation
                <select className={CONTROL} disabled={!editingWidget.measure || editingWidget.measure === "*"} value={!editingWidget.measure || editingWidget.measure === "*" ? "count" : editingWidget.agg}
                  onChange={e => updateWidget({ agg: e.target.value as BIWidgetConfig["agg"] })}>
                  <option value="count">Count</option>
                  <option value="avg">Average</option>
                  <option value="sum">Sum</option>
                  <option value="min">Minimum</option>
                  <option value="max">Maximum</option>
                </select>
              </label>
              {editingWidget.type !== "kpi" && (
                <>
                  <label>Sort by
                    <select className={CONTROL} value={editingWidget.sort ?? "auto"} onChange={e => updateWidget({ sort: e.target.value as BIWidgetConfig["sort"] })}>
                      <option value="auto">Automatic</option>
                      <option value="dimensionAsc">Dimension ascending</option>
                      <option value="dimensionDesc">Dimension descending</option>
                      <option value="metricAsc">Measure ascending</option>
                      <option value="metricDesc">Measure descending</option>
                    </select>
                  </label>
                  <label>Maximum groups
                    <Input className="mt-1" type="number" min={1} max={500} value={editingWidget.limit ?? 12}
                      onChange={e => updateWidget({ limit: e.target.value === "" ? undefined : Math.max(1, Math.min(500, Math.trunc(Number(e.target.value)))) })} />
                  </label>
                </>
              )}
              <label>Number format
                <select className={CONTROL} value={editingWidget.numberFormat ?? "standard"} onChange={e => updateWidget({ numberFormat: e.target.value as BIWidgetConfig["numberFormat"] })}>
                  <option value="standard">Standard</option>
                  <option value="compact">Compact</option>
                </select>
              </label>
              <div className="grid grid-cols-2 gap-2">
                <label>Width (columns)
                  <select className={CONTROL} value={visualWidth(editingWidget)}
                    onChange={event => updateWidget({ width: Number(event.target.value) })}>
                    {Array.from({ length: 10 }, (_, index) => index + 3).map(width => <option key={width}>{width}</option>)}
                  </select>
                </label>
                <label>Height (px)
                  <Input className="mt-1" type="number" min={160} max={640} value={editingWidget.height ?? 260}
                    onChange={event => updateWidget({ height: event.target.value === "" ? undefined : Number(event.target.value) })}
                    onBlur={() => updateWidget({ height: visualHeight(editingWidget) })} />
                </label>
              </div>
              {editingWidget.type !== "table" && (
                <div className="flex flex-wrap items-center gap-2">
                  <label className="flex items-center gap-2">
                    Color
                    <input type="color" value={editingWidget.color ?? palette[0]} onChange={e => updateWidget({ color: e.target.value })} className="h-8 w-10 cursor-pointer" />
                  </label>
                  <Button type="button" variant="ghost" size="sm" disabled={!editingWidget.color} onClick={() => updateWidget({ color: undefined })}>Use theme</Button>
                </div>
              )}
              {editingWidget.type !== "kpi" && editingWidget.type !== "table" && (
                <label className="flex items-center gap-2"><input type="checkbox" checked={editingWidget.showLabels ?? false}
                  onChange={e => updateWidget({ showLabels: e.target.checked })} />Show value labels</label>
              )}
            </div>
          </aside>
        )}
      </div>
    </section>
  );
}

function BIWidgetCard({
  widget,
  preview,
  datasetId,
  filters,
  palette,
  isEditing,
  activeFilters,
  isDateDimension,
  onSelectEdit,
  onDelete,
  onCrossFilter,
}: {
  widget: BIWidgetConfig;
  preview: boolean;
  datasetId: string;
  filters: QueryFilters;
  palette: string[];
  isEditing: boolean;
  activeFilters: Selection[];
  isDateDimension: boolean;
  onSelectEdit: () => void;
  onDelete: () => void;
  onCrossFilter: (col: string, val: string | null) => void;
}) {
  const { dimension: dimKey, metric: metricAlias, measureLabel, query: request } = buildWidgetQuery(widget, filters, isDateDimension);
  const queryKey = JSON.stringify(request);
  const query = useMemo(() => JSON.parse(queryKey) as BIQuery, [queryKey]);
  const shape = JSON.stringify({ ...query, filters: [] });
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{
    datasetId: string;
    query: typeof query;
    shape: string;
    attempt: number;
    data?: Awaited<ReturnType<typeof api.runBIQuery>>;
    error?: string;
  }>();
  const currentResult = result?.datasetId === datasetId && result.query === query && result.attempt === attempt
    ? result
    : undefined;
  const { data, error } = currentResult ?? {};
  const loading = !currentResult;
  const previousData = loading && result?.datasetId === datasetId && result.shape === shape && result.data?.rows.length
    ? result.data
    : undefined;
  const visibleData = data ?? previousData;

  useEffect(() => {
    const controller = new AbortController();
    api.runBIQuery(datasetId, query, controller.signal)
      .then(res => {
        if (!controller.signal.aborted) {
          setResult({ datasetId, query, shape, attempt, data: res });
        }
      })
      .catch(e => {
        if (!controller.signal.aborted) {
          setResult({ datasetId, query, shape, attempt, error: e?.message || "Could not load visualization." });
        }
      });
    return () => controller.abort();
  }, [datasetId, query, shape, attempt]);

  const exportCsv = () => {
    if (!data?.rows?.length) return;
    const csv = csvFile({
      widget,
      dimension: dimKey,
      metric: metricAlias,
      measureLabel,
      result: data,
    });
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${fileName(widget.title)}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const rows = visibleData?.rows ?? [];
  const numberFormat = widgetNumberFormat(widget);
  const formatNumber = (value: unknown) => typeof value === "number" && Number.isFinite(value) ? numberFormat.format(value) : "—";
  const color = /^#[\da-f]{6}$/i.test(widget.color ?? "") ? widget.color! : palette[0];
  const height = visualHeight(widget);

  return (
    <article aria-label={widget.title} className={`bi-card min-w-0 p-4 flex flex-col ${
      isEditing ? "ring-2 ring-primary border-primary/40" : ""
    }`}>
      <div className={`mb-3 flex items-start gap-2 ${preview ? "" : "pr-16"}`}>
        <Layers aria-hidden="true" className="mt-1 size-4 shrink-0 text-primary" />
        <div className="min-w-0">
          <h4 className="break-words text-sm font-semibold">{widget.title}</h4>
          <p className="break-words text-xs text-muted-foreground">{measureLabel}{dimKey && ` by ${dimKey}`}</p>
        </div>
        <div className="ml-auto flex items-center gap-0.5 opacity-75 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100">
          {data?.rows?.length ? (
            <button onClick={exportCsv} title="Export CSV" className="p-1.5 text-muted-foreground hover:text-foreground rounded">
              <Download className="w-3.5 h-3.5" />
            </button>
          ) : null}
          {!preview && (
            <>
              <button onClick={onSelectEdit} title="Configure Visual" aria-label={`Configure ${widget.title}`} aria-pressed={isEditing} className="rounded p-1.5 text-muted-foreground hover:bg-muted hover:text-primary">
                <Settings2 className="w-3.5 h-3.5" />
              </button>
              <button onClick={onDelete} title="Remove Visual" aria-label={`Remove ${widget.title}`} className="rounded p-1.5 text-muted-foreground hover:text-destructive">
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </>
          )}
        </div>
      </div>

      <div className="relative" style={{ minHeight: widget.height !== undefined ? height : undefined }}>
      {previousData && (
        <div role="status" className="pointer-events-none absolute inset-x-0 top-3 z-10 flex justify-center">
          <span className="inline-flex items-center gap-2 rounded-md border bg-card px-2.5 py-1 text-xs font-medium shadow-sm">
            <Loader2 aria-hidden="true" className="size-3 motion-safe:animate-spin" />
            Updating visualization…
          </span>
        </div>
      )}
      <div inert={Boolean(previousData)}
        className={previousData ? "opacity-40 motion-safe:transition-opacity motion-safe:duration-150" : undefined}>
      {loading && !previousData ? (
        <div role="status" className="flex items-center justify-center gap-2 rounded-md bg-muted/40 text-sm text-muted-foreground"
          style={{ minHeight: widget.type === "kpi" ? 64 : height }}>
          <Loader2 aria-hidden="true" className="size-4 motion-safe:animate-spin" />
          Loading visualization…
        </div>
      ) : error ? (
        <div className="flex flex-wrap items-center gap-3 rounded-md border border-destructive/20 p-3">
          <p role="alert" className="flex-1 text-sm text-destructive">{error}</p>
          <button type="button" onClick={() => setAttempt(value => value + 1)} className="rounded-md bg-secondary px-3 py-1.5 text-sm font-medium text-secondary-foreground">
            Retry
          </button>
        </div>
      ) : !rows.length ? (
        <p className="py-8 text-center text-sm text-muted-foreground">No data matches the current selection.</p>
      ) : widget.type === "kpi" ? (
        <div className="py-3">
          <p className="bi-kpi-value text-3xl font-semibold" style={{ color }}>{formatNumber(rows[0]?.[metricAlias])}</p>
          <p className="mt-1 text-xs text-muted-foreground">{visibleData?.filteredRows.toLocaleString()} matching rows</p>
        </div>
      ) : dimKey && widget.type !== "table" ? (
        <WidgetChart
          type={widget.type}
          title={widget.title}
          rows={rows}
          dimension={dimKey}
          metric={metricAlias}
          measureLabel={measureLabel}
          color={color}
          palette={widget.color ? [color, ...palette.filter(entry => entry !== color)] : palette}
          showLabels={Boolean(widget.showLabels)}
          height={height}
          activeFilters={activeFilters}
          formatNumber={formatNumber}
          onCrossFilter={onCrossFilter}
        />
      ) : (
        <div
          className="overflow-auto rounded-md border border-border/70"
          style={{ maxHeight: widget.height !== undefined ? height : 300 }}
        >
          <table className="w-full border-collapse text-xs">
            <thead className="sticky top-0 z-10 bg-muted/90 backdrop-blur-xs border-b border-border text-left">
              <tr>
                {dimKey && (
                  <th scope="col" className="px-3 py-2 font-semibold text-muted-foreground">
                    {dimKey}
                  </th>
                )}
                <th scope="col" className="px-3 py-2 text-right font-semibold text-muted-foreground">
                  {measureLabel}
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {rows.map((row, idx) => {
                const dimVal = dimKey ? (row[dimKey] == null ? null : String(row[dimKey])) : null;
                const isSelected = Boolean(dimKey && activeFilters.some(f => f.column === dimKey && f.value === dimVal));
                return (
                  <tr
                    key={idx}
                    onClick={dimKey ? () => onCrossFilter(dimKey, dimVal) : undefined}
                    className={`${dimKey ? "cursor-pointer hover:bg-accent/60" : ""} ${isSelected ? "bg-accent font-medium" : ""}`}
                  >
                    {dimKey && (
                      <td className="px-3 py-1.5 font-medium text-foreground truncate max-w-[220px]">
                        {labelValue(dimVal)}
                      </td>
                    )}
                    <td className="px-3 py-1.5 text-right font-mono tabular-nums text-foreground">
                      {formatNumber(row[metricAlias])}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      </div>
      </div>
    </article>
  );
}

function WidgetChart({
  type, title, rows, dimension, metric, measureLabel, color, palette, showLabels, height,
  activeFilters, formatNumber, onCrossFilter,
}: {
  type: Exclude<BIWidgetConfig["type"], "kpi" | "table">;
  title: string;
  rows: Record<string, unknown>[];
  dimension: string;
  metric: string;
  measureLabel: string;
  color: string;
  palette: string[];
  showLabels: boolean;
  height: number;
  activeFilters: Selection[];
  formatNumber: (value: unknown) => string;
  onCrossFilter: (column: string, value: string | null) => void;
}) {
  const selectId = useId();
  const selected = new Set(activeFilters.filter(filter => filter.column === dimension).map(filter => filter.value));
  const points = rows.map(row => {
    const value = row[dimension] == null ? null : String(row[dimension]);
    return {
      value,
      label: labelValue(value),
      x: value == null || !value.trim() ? NaN : Number(value),
      metric: typeof row[metric] === "number" ? row[metric] : null,
    };
  });
  const plotted = type === "scatter" ? points.filter(point => Number.isFinite(point.x) && point.metric != null) : points;
  const selectPoint = (index: string | number | undefined) => {
    if (index == null) return;
    const point = plotted[Number(index)];
    if (point) onCrossFilter(dimension, point.value);
  };
  const grid = <CartesianGrid stroke="var(--border)" strokeDasharray="3 4" vertical={false} />;
  const axis = { tick: { fontSize: 11, fill: "var(--muted-foreground)" }, axisLine: false, tickLine: false };
  const xAxis = <XAxis {...axis} dataKey="label" minTickGap={16} tickFormatter={(label: string) => label.length > 15 ? label.slice(0, 14) + "…" : label} />;
  const yAxis = <YAxis {...axis} width={54} tickFormatter={formatNumber} />;
  const tooltip = <Tooltip formatter={value => [formatNumber(value), measureLabel]} labelStyle={{ fontWeight: 600 }}
    contentStyle={{ borderColor: "var(--border)", borderRadius: 8, background: "var(--popover)", fontSize: 12 }} />;
  const labels = showLabels ? <LabelList dataKey="metric" position="top" fontSize={11} formatter={formatNumber} /> : null;
  const canRenderDonut = plotted.every(point => (point.metric ?? 0) >= 0) && plotted.some(point => (point.metric ?? 0) > 0);
  const margins = { top: showLabels ? 18 : 8, right: 12, bottom: 4, left: 0 };

  return (
    <>
      {type === "scatter" && !plotted.length ? (
        <p className="py-6 text-center text-sm text-muted-foreground">Select a numeric dimension and measure to plot points.</p>
      ) : type === "donut" && !canRenderDonut ? (
        <p className="py-6 text-center text-sm text-muted-foreground">A donut chart needs non-negative values and a positive total.</p>
      ) : (
        <div role="group" aria-label={title + " chart"} className="min-w-0">
          <ResponsiveContainer width="100%" height={height}>
            {type === "bar" ? (
              <BarChart data={plotted} margin={margins}>
                {grid}{xAxis}{yAxis}{tooltip}
                <Bar dataKey="metric" name={measureLabel} radius={[5, 5, 0, 0]} maxBarSize={48} cursor="pointer"
                  isAnimationActive={false} onClick={(_, index) => selectPoint(index)}>
                  {labels}
                  {plotted.map((point, index) => <Cell key={index} fill={color} fillOpacity={!selected.size || selected.has(point.value) ? 1 : 0.35} />)}
                </Bar>
              </BarChart>
            ) : type === "line" ? (
              <LineChart data={plotted} margin={margins} onClick={state => selectPoint(state.activeTooltipIndex)}>
                {grid}{xAxis}{yAxis}{tooltip}
                <Line dataKey="metric" name={measureLabel} stroke={color} strokeWidth={2.5} dot={{ r: 3 }} activeDot={{ r: 6, cursor: "pointer" }} isAnimationActive={false}>{labels}</Line>
              </LineChart>
            ) : type === "area" ? (
              <AreaChart data={plotted} margin={margins} onClick={state => selectPoint(state.activeTooltipIndex)}>
                {grid}{xAxis}{yAxis}{tooltip}
                <Area dataKey="metric" name={measureLabel} stroke={color} fill={color} fillOpacity={0.18} strokeWidth={2.5}
                  dot={{ r: 3 }} activeDot={{ r: 6, cursor: "pointer" }} isAnimationActive={false}>{labels}</Area>
              </AreaChart>
            ) : type === "scatter" ? (
              <ScatterChart margin={margins}>
                {grid}
                <XAxis {...axis} type="number" dataKey="x" name={dimension} tickFormatter={formatNumber} />
                <YAxis {...axis} type="number" dataKey="metric" name={measureLabel} width={54} tickFormatter={formatNumber} />
                <Tooltip formatter={(value, name) => [formatNumber(value), name]} />
                <Scatter name={measureLabel} data={plotted} fill={color} cursor="pointer" isAnimationActive={false} onClick={(_, index) => selectPoint(index)}>
                  {labels}
                </Scatter>
              </ScatterChart>
            ) : (
              <PieChart>
                {tooltip}
                {plotted.length <= 8 && <Legend wrapperStyle={{ fontSize: 11 }} />}
                <Pie data={plotted} dataKey="metric" nameKey="label" innerRadius="39%" outerRadius="66%" paddingAngle={1}
                  label={showLabels ? entry => formatNumber(entry.value) : false}
                  cursor="pointer" isAnimationActive={false} onClick={(_, index) => selectPoint(index)}>
                  {plotted.map((point, index) => <Cell key={index} fill={palette[index % palette.length]} fillOpacity={!selected.size || selected.has(point.value) ? 1 : 0.35} />)}
                </Pie>
              </PieChart>
            )}
          </ResponsiveContainer>
        </div>
      )}
      {plotted.length > 0 && (
        <div className="mt-2 flex flex-wrap items-center gap-2 border-t pt-2">
          <label htmlFor={selectId} className="text-xs font-medium text-muted-foreground">Filter report by {dimension}</label>
          <select id={selectId} className="min-h-8 min-w-0 max-w-full rounded-md border bg-card px-2 text-sm" value=""
            onChange={event => selectPoint(event.target.value)}>
            <option value="" disabled>Select a value</option>
            {plotted.map((point, index) => <option key={index} value={index}>{point.label}{selected.has(point.value) ? " (selected)" : ""}</option>)}
          </select>
        </div>
      )}
    </>
  );
}
