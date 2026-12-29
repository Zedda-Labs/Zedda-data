"use client";

import { useState, useEffect, useMemo, useRef } from "react";
import { useAutoSage } from "@/lib/store";
import * as api from "@/lib/api";
import { Wand2, Loader2, Plus, Trash2, Play, History, FileText, AlertTriangle, CheckCircle2, ArrowRight } from "lucide-react";
import type { CleaningStep, CleaningStepType } from "@/lib/types";
import { cn } from "@/lib/utils";
import { toast } from "sonner";

const STEP_LABELS: Record<CleaningStepType, string> = {
  drop_column: "Drop Column",
  drop_row: "Drop Rows",
  fill_missing: "Fill Missing",
  drop_missing: "Drop Missing",
  remove_duplicates: "Remove Duplicates",
  convert_type: "Convert Type",
  parse_datetime: "Parse Datetime",
  encode_categorical: "Encode Categorical",
  scale_numeric: "Scale Numeric",
  clip_outliers: "Clip Outliers",
  normalize_text: "Normalize Text",
  fix_invalid: "Fix Invalid Values",
};

export function RefineStage() {
  const { currentProjectId, projects, autoClean, applyCleaning, backendDatasetIds, backendReady } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);
  const [previewState, setPreviewState] = useState<{ datasetId: string; seq: number; rows: any[]; columns: string[] } | null>(null);
  const [refreshSeq, setRefreshSeq] = useState(0);
  const [failedKey, setFailedKey] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [showAddStep, setShowAddStep] = useState(false);
  const refreshTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (refreshTimerRef.current) clearTimeout(refreshTimerRef.current);
    };
  }, []);

  const schedulePreviewRefresh = () => {
    if (refreshTimerRef.current) clearTimeout(refreshTimerRef.current);
    refreshTimerRef.current = setTimeout(() => {
      setRefreshSeq(s => s + 1);
    }, 200);
  };
  const [recommendedState, setRecommendedState] = useState<{
    datasetId: string;
    steps: Array<{ type: string; column?: string; params?: Record<string, any>; reason?: string; preselected?: boolean }>;
  } | null>(null);
  const [selectedRecs, setSelectedRecs] = useState<Record<number, boolean>>({});
  const [rulesError, setRulesError] = useState<string | null>(null);

  const datasetId = currentProjectId
    ? (project?.activeDatasetId || backendDatasetIds[currentProjectId] || project?.source?.id)
    : undefined;
  const preview = previewState && previewState.datasetId === datasetId ? previewState : null;
  const currentKey = datasetId ? `${datasetId}:${refreshSeq}` : null;
  const loading = Boolean(datasetId) &&
    (!previewState || previewState.datasetId !== datasetId || previewState.seq !== refreshSeq) &&
    failedKey !== currentKey;

  useEffect(() => {
    if (!datasetId) return;
    let active = true;
    const seq = refreshSeq;
    const key = `${datasetId}:${seq}`;
    api.getDatasetPreview(datasetId, 25)
      .then(p => {
        if (active) setPreviewState({ datasetId, seq, columns: p.columns, rows: p.rows });
      })
      .catch(err => {
        console.error(err);
        if (active) setFailedKey(key);
      });
    return () => { active = false; };
  }, [datasetId, refreshSeq]);

  useEffect(() => {
    if (!datasetId || !backendReady) return;
    let active = true;
    api.getAutoCleanSteps(datasetId)
      .then(res => {
        if (!active) return;
        const steps = res.steps || [];
        setRecommendedState({ datasetId, steps });
        const defaults: Record<number, boolean> = {};
        steps.forEach((s, idx) => {
          // Column removal is NEVER preselected
          defaults[idx] = s.type !== "drop_column" && s.preselected !== false;
        });
        setSelectedRecs(defaults);
        setRulesError(null);
      })
      .catch(err => {
        if (!active) return;
        setRulesError(err?.message || "Failed to load cleaning rules from backend.");
      });
    return () => { active = false; };
  }, [datasetId, backendReady, refreshSeq]);

  if (!project || !project.profile) {
    return <div className="text-sm text-stone-500">Profile the dataset first.</div>;
  }

  const recommendations = recommendedState && recommendedState.datasetId === datasetId ? recommendedState.steps : [];

  const handleAutoClean = async () => {
    if (!backendReady) {
      const msg = "Backend is offline — cleaning rules can only be loaded and applied when the backend is online.";
      setRulesError(msg);
      toast.error(msg);
      return;
    }
    setRulesError(null);
    setRunning(true);
    try {
      await autoClean();
      toast.success("Auto-cleaning applied");
      schedulePreviewRefresh();
    } catch (e: any) {
      const msg = e?.message || String(e);
      setRulesError(msg);
      toast.error(`Auto-clean failed: ${msg}`);
    } finally {
      setRunning(false);
    }
  };

  const handleApplySelectedRecommendations = async () => {
    if (!backendReady) {
      const msg = "Backend is offline — cannot apply cleaning steps.";
      setRulesError(msg);
      toast.error(msg);
      return;
    }
    const chosen = recommendations.filter((_, idx) => Boolean(selectedRecs[idx]));
    if (chosen.length === 0) return;
    setRunning(true);
    try {
      const steps: CleaningStep[] = chosen.map((s, idx) => ({
        id: `rec_${Date.now()}_${idx}`,
        type: s.type as CleaningStepType,
        column: s.column,
        params: s.params || {},
        description: s.reason || s.type.replace(/_/g, " "),
        reason: s.reason || "Backend recommendation",
        appliedAt: 0,
        autoGenerated: true,
      }));
      await applyCleaning(steps);
      toast.success(`Applied ${steps.length} cleaning step(s)`);
      setTimeout(() => setRefreshSeq(s => s + 1), 200);
    } catch (e: any) {
      const msg = e?.message || String(e);
      setRulesError(msg);
      toast.error(`Failed to apply steps: ${msg}`);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6 max-w-6xl">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold">Refine your dataset</h2>
          <p className="text-sm text-stone-500 mt-0.5">Apply reversible cleaning transformations. Every step is logged and auditable.</p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={() => setShowAddStep(s => !s)}
            className="text-xs px-3 py-1.5 border border-stone-300 rounded hover:bg-stone-100 flex items-center gap-1.5"
          >
            <Plus className="w-3.5 h-3.5" /> Add Step
          </button>
          <button
            onClick={handleAutoClean}
            disabled={running}
            className="text-xs px-3 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800 flex items-center gap-1.5 disabled:opacity-50"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Wand2 className="w-3.5 h-3.5" />}
            {running ? "Running…" : "Run Auto-Clean"}
          </button>
        </div>
      </div>

      {(!backendReady || rulesError) && (
        <div className="border border-red-200 bg-red-50 rounded-md p-3 flex items-center gap-2 text-xs text-red-800">
          <AlertTriangle className="w-4 h-4 text-red-600 shrink-0" />
          <span>
            {!backendReady
              ? "Backend is offline — cleaning rules are available only from the Core Engine backend."
              : rulesError}
          </span>
        </div>
      )}

      {showAddStep && (
        <ManualStepBuilder
          project={project}
          onCancel={() => setShowAddStep(false)}
          onApply={async (step) => {
            setRunning(true);
            try {
              await applyCleaning([step]);
              toast.success("Cleaning step applied");
              setShowAddStep(false);
              schedulePreviewRefresh();
            } catch (e: any) {
              toast.error(`Step failed: ${e?.message || e}`);
            } finally {
              setRunning(false);
            }
          }}
        />
      )}

      {/* Backend cleaning recommendations (column drops never preselected) */}
      {backendReady && recommendations.length > 0 && !project.cleaning && (
        <div className="border border-stone-200 rounded-md p-4 space-y-3 bg-stone-50/50">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold text-stone-900">Backend Recommended Cleaning Steps</h3>
              <p className="text-[11px] text-stone-500 mt-0.5">
                Rules come strictly from the backend. Column removal steps require explicit opt-in selection.
              </p>
            </div>
            <button
              type="button"
              onClick={() => void handleApplySelectedRecommendations()}
              disabled={running || recommendations.every((_, idx) => !selectedRecs[idx])}
              className="text-xs px-3 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800 disabled:opacity-50"
            >
              Apply Selected
            </button>
          </div>
          <div className="space-y-1.5">
            {recommendations.map((s, idx) => (
              <label key={idx} className="flex items-center gap-2.5 bg-white border border-stone-200 rounded px-3 py-2 text-xs cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(selectedRecs[idx])}
                  onChange={e => setSelectedRecs(prev => ({ ...prev, [idx]: e.target.checked }))}
                />
                <span className="font-medium text-stone-900">{STEP_LABELS[s.type as CleaningStepType] || s.type}</span>
                {s.column && <span className="font-mono text-stone-600">{s.column}</span>}
                {s.type === "drop_column" && (
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-100 text-amber-800">
                    Column removal (opt-in)
                  </span>
                )}
                <span className="text-[11px] text-stone-500 ml-auto">{s.reason}</span>
              </label>
            ))}
          </div>
        </div>
      )}

      {/* Cleaning summary */}
      {project.cleaning ? (
        <CleaningSummary cleaning={project.cleaning} />
      ) : (
        <div className="border border-dashed border-stone-300 rounded-md p-6 text-center">
          <Wand2 className="w-6 h-6 mx-auto text-stone-300 mb-2" />
          <p className="text-sm text-stone-600">No cleaning applied yet</p>
          <p className="text-xs text-stone-400 mt-1">Click &quot;Run Auto-Clean&quot; to apply recommended steps automatically, or add a manual step.</p>
        </div>
      )}

      {/* Cleaning steps log */}
      {project.cleaning && project.cleaning.steps.length > 0 && (
        <div className="border border-stone-200 rounded-md">
          <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
            <History className="w-4 h-4 text-stone-500" />
            <span className="text-xs font-medium">Cleaning Pipeline ({project.cleaning.steps.length} steps)</span>
          </div>
          <div className="divide-y divide-stone-100">
            {project.cleaning.steps.map((step, i) => (
              <div key={step.id} className="px-4 py-2 flex items-start gap-3">
                <span className="text-[10px] font-mono text-stone-400 mt-0.5">{String(i + 1).padStart(2, "0")}</span>
                <div className="flex-1">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-medium">{STEP_LABELS[step.type]}</span>
                    {step.column && <span className="text-xs font-mono text-stone-500">{step.column}</span>}
                    {step.autoGenerated && <span className="text-[9px] px-1 py-0.5 bg-stone-100 text-stone-500 rounded">auto</span>}
                  </div>
                  <p className="text-[11px] text-stone-500 mt-0.5">{step.reason}</p>
                </div>
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Cleaning log */}
      {project.cleaning && project.cleaning.log.length > 0 && (
        <div className="border border-stone-200 rounded-md">
          <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
            <FileText className="w-4 h-4 text-stone-500" />
            <span className="text-xs font-medium">Execution Log</span>
          </div>
          <pre className="text-[11px] font-mono p-3 max-h-48 overflow-y-auto text-stone-600">
            {project.cleaning.log.join("\n")}
          </pre>
        </div>
      )}

      {/* Data preview */}
      {loading ? (
        <div className="text-xs text-stone-400 flex items-center gap-2">
          <Loader2 className="w-3 h-3 animate-spin" /> Loading data…
        </div>
      ) : preview && preview.rows.length > 0 ? (
        <div className="border border-stone-200 rounded-md overflow-hidden">
          <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
            <FileText className="w-4 h-4 text-stone-500" />
            <span className="text-xs font-medium">
              {project.cleaning ? "Cleaned" : "Raw"} Data Preview ({preview.rows.length} rows × {preview.columns.length} cols)
            </span>
          </div>
          <div className="overflow-auto max-h-96">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-stone-50">
                <tr className="border-b border-stone-200 text-stone-500 text-left">
                  {preview.columns.map(c => (
                    <th key={c} className="px-3 py-1.5 font-medium whitespace-nowrap">{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-100">
                {preview.rows.map((row, i) => (
                  <tr key={i} className="hover:bg-stone-50">
                    {preview.columns.map(c => (
                      <td key={c} className="px-3 py-1.5 font-mono text-stone-700 whitespace-nowrap max-w-[200px] truncate">
                        {row[c] === null || row[c] === undefined ? <span className="text-stone-300">null</span> : String(row[c])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </div>
  );
}

function CleaningSummary({ cleaning }: { cleaning: any }) {
  const delta = cleaning.afterQuality - cleaning.beforeQuality;
  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
      <SummaryStat label="Quality" value={`${cleaning.beforeQuality} → ${cleaning.afterQuality}`} delta={delta > 0 ? `+${delta}` : delta < 0 ? `${delta}` : "no change"} positive={delta >= 0} />
      <SummaryStat label="Rows" value={`${cleaning.beforeRowCount} → ${cleaning.afterRowCount}`} delta={`${cleaning.afterRowCount - cleaning.beforeRowCount}`} positive={cleaning.afterRowCount >= cleaning.beforeRowCount * 0.5} />
      <SummaryStat label="Columns" value={`${cleaning.beforeColCount} → ${cleaning.afterColCount}`} delta={`${cleaning.afterColCount - cleaning.beforeColCount}`} positive={cleaning.afterColCount >= cleaning.beforeColCount * 0.5} />
      <SummaryStat label="Steps" value={`${cleaning.steps.length}`} delta="applied" positive={true} />
    </div>
  );
}

function SummaryStat({ label, value, delta, positive }: { label: string; value: string; delta: string; positive: boolean }) {
  return (
    <div className="border border-stone-200 rounded-md p-3">
      <p className="text-[10px] text-stone-500 uppercase tracking-wider">{label}</p>
      <p className="text-sm font-semibold tabular-nums">{value}</p>
      <p className={cn("text-[10px]", positive ? "text-emerald-600" : "text-amber-600")}>{delta}</p>
    </div>
  );
}

// ============================================================
// MANUAL STEP BUILDER
// ============================================================

function ManualStepBuilder({
  project,
  onCancel,
  onApply,
}: {
  project: any;
  onCancel: () => void;
  onApply: (step: CleaningStep) => void;
}) {
  const [type, setType] = useState<CleaningStepType>("fill_missing");
  const [column, setColumn] = useState<string>("");
  const [strategy, setStrategy] = useState("median");
  const [method, setMethod] = useState("label");
  const [dropCondition, setDropCondition] = useState<"isnull" | "eq" | "neq" | "gt" | "lt">("isnull");
  const [dropValue, setDropValue] = useState("");
  const [newType, setNewType] = useState("float");
  const [reason, setReason] = useState("");

  const handleTypeChange = (nextType: CleaningStepType) => {
    setType(nextType);
    if (nextType === "scale_numeric") setMethod("standard");
    else if (nextType === "clip_outliers") setMethod("iqr");
    else if (nextType === "encode_categorical") setMethod("label");
  };

  const columns = useMemo(
    () => project.profile?.columns || [],
    [project.profile?.columns]
  );
  const activeColumn = columns.some((c: any) => c.name === column)
    ? column
    : (columns[0]?.name || "");

  const needsColumn = [
    "drop_column", "drop_row", "fill_missing", "drop_missing", "convert_type",
    "parse_datetime", "encode_categorical", "scale_numeric", "clip_outliers",
    "normalize_text", "fix_invalid",
  ].includes(type);

  const buildStep = (): CleaningStep => {
    const params: any = {};
    if (type === "fill_missing") params.strategy = strategy;
    if (type === "encode_categorical") params.method = method;
    if (type === "convert_type") params.new_type = newType;
    if (type === "scale_numeric") params.method = method === "minmax" ? "minmax" : "standard";
    if (type === "clip_outliers") params.method = method === "zscore" ? "zscore" : "iqr";
    if (type === "drop_row") {
      params.condition = dropCondition;
      if (dropCondition !== "isnull") {
        const numVal = Number(dropValue);
        params.value = dropValue !== "" && !Number.isNaN(numVal) && (dropCondition === "gt" || dropCondition === "lt")
          ? numVal
          : dropValue;
      }
    }
    if (type === "fix_invalid") params.invalid_values = ["", "NA", "N/A", "null", "NULL", "None", "?"];

    const description = `${STEP_LABELS[type]}${needsColumn && activeColumn ? ` on "${activeColumn}"` : ""}`;
    return {
      id: `manual_${Date.now()}`,
      type,
      column: needsColumn ? activeColumn : undefined,
      params,
      description,
      reason: reason || "Manual step",
      appliedAt: 0,
      autoGenerated: false,
    };
  };

  return (
    <div className="border border-stone-300 rounded-md p-4 space-y-3 bg-stone-50">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium">Add Manual Cleaning Step</span>
        <button onClick={onCancel} className="text-xs text-stone-400 hover:text-stone-600">cancel</button>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className="text-[10px] text-stone-500 uppercase tracking-wider">Step type</label>
          <select
            value={type}
            onChange={e => handleTypeChange(e.target.value as CleaningStepType)}
            className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5"
          >
            {Object.entries(STEP_LABELS).map(([k, v]) => (
              <option key={k} value={k}>{v}</option>
            ))}
          </select>
        </div>

        {needsColumn && (
          <div>
            <label className="text-[10px] text-stone-500 uppercase tracking-wider">Column</label>
            <select
              value={activeColumn}
              onChange={e => setColumn(e.target.value)}
              className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5"
            >
              {columns.map((c: any) => (
                <option key={c.name} value={c.name}>{c.name} ({c.type})</option>
              ))}
            </select>
          </div>
        )}

        {type === "drop_row" && (
          <>
            <div>
              <label className="text-[10px] text-stone-500 uppercase tracking-wider">Condition</label>
              <select
                value={dropCondition}
                onChange={e => setDropCondition(e.target.value as any)}
                className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5"
              >
                <option value="isnull">Is Null / Empty</option>
                <option value="eq">Equals (==)</option>
                <option value="neq">Not Equals (!=)</option>
                <option value="gt">Greater Than (&gt;)</option>
                <option value="lt">Less Than (&lt;)</option>
              </select>
            </div>
            {dropCondition !== "isnull" && (
              <div>
                <label className="text-[10px] text-stone-500 uppercase tracking-wider">Comparison Value</label>
                <input
                  type="text"
                  value={dropValue}
                  onChange={e => setDropValue(e.target.value)}
                  placeholder="Value to match..."
                  className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5"
                />
              </div>
            )}
          </>
        )}

        {type === "fill_missing" && (
          <div>
            <label className="text-[10px] text-stone-500 uppercase tracking-wider">Strategy</label>
            <select value={strategy} onChange={e => setStrategy(e.target.value)} className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5">
              <option value="mean">Mean (numeric only)</option>
              <option value="median">Median (numeric only)</option>
              <option value="mode">Mode</option>
              <option value="constant">Constant</option>
              <option value="ffill">Forward Fill</option>
              <option value="bfill">Backward Fill</option>
            </select>
          </div>
        )}

        {(type === "encode_categorical" || type === "scale_numeric") && (
          <div>
            <label className="text-[10px] text-stone-500 uppercase tracking-wider">Method</label>
            <select value={method} onChange={e => setMethod(e.target.value)} className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5">
              {type === "encode_categorical" ? (
                <>
                  <option value="label">Label Encoding</option>
                  <option value="one_hot">One-Hot Encoding</option>
                </>
              ) : (
                <>
                  <option value="standard">Standard (z-score)</option>
                  <option value="minmax">Min-Max</option>
                </>
              )}
            </select>
          </div>
        )}

        {type === "convert_type" && (
          <div>
            <label className="text-[10px] text-stone-500 uppercase tracking-wider">Target type</label>
            <select value={newType} onChange={e => setNewType(e.target.value)} className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5">
              <option value="float">Float</option>
              <option value="int">Integer</option>
              <option value="str">String</option>
              <option value="bool">Boolean</option>
            </select>
          </div>
        )}

        {type === "clip_outliers" && (
          <div>
            <label className="text-[10px] text-stone-500 uppercase tracking-wider">Method</label>
            <select value={method} onChange={e => setMethod(e.target.value)} className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5">
              <option value="iqr">IQR (1.5x)</option>
              <option value="zscore">Z-score (&gt;3)</option>
            </select>
          </div>
        )}
      </div>

      <div>
        <label className="text-[10px] text-stone-500 uppercase tracking-wider">Reason (optional)</label>
        <input
          type="text"
          value={reason}
          onChange={e => setReason(e.target.value)}
          placeholder="Why this step?"
          className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5"
        />
      </div>

      <button
        onClick={() => onApply(buildStep())}
        className="text-xs px-3 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800 flex items-center gap-1.5"
      >
        <Play className="w-3 h-3" /> Apply Step
      </button>
    </div>
  );
}
