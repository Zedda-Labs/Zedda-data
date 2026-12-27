"use client";

import { useState, useEffect, useCallback, useRef } from "react";
import { useAutoSage } from "@/lib/store";
import * as api from "@/lib/api";
import { Loader2, ScanLine, Table2, AlertTriangle, CheckCircle2, FileText } from "lucide-react";
import { cn } from "@/lib/utils";
import { toast } from "sonner";
import type { SuggestedTypeConversion } from "@/lib/types";

export function ProfileStage() {
  const { currentProjectId, projects, runProfile, approveTypeConversions, backendDatasetIds } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);
  const [previewState, setPreviewState] = useState<{ datasetId: string; rows: any[]; columns: string[] } | null>(null);
  const [failedDatasetId, setFailedDatasetId] = useState<string | null>(null);
  const [profileError, setProfileError] = useState<string | null>(null);
  const [isProfiling, setIsProfiling] = useState(false);
  const profilingKeyRef = useRef<string | null>(null);

  const datasetId = currentProjectId
    ? (project?.activeDatasetId || backendDatasetIds[currentProjectId] || project?.source?.id)
    : undefined;
  const preview = previewState && previewState.datasetId === datasetId ? previewState : null;
  const loadingPreview = Boolean(datasetId) && previewState?.datasetId !== datasetId && failedDatasetId !== datasetId;

  const projectId = project?.id;
  const projectSource = project?.source;
  const projectProfile = project?.profile;

  const triggerProfile = useCallback(async (force = false) => {
    if (!projectId) return;
    setProfileError(null);
    setIsProfiling(true);
    try {
      await runProfile(force ? { force: true } : undefined);
    } catch (e: any) {
      setProfileError(e?.message || "Failed to profile dataset.");
    } finally {
      setIsProfiling(false);
    }
  }, [projectId, runProfile]);

  useEffect(() => {
    if (!datasetId) return;
    let isSubscribed = true;
    api.getDatasetPreview(datasetId, 25)
      .then(p => {
        if (isSubscribed) setPreviewState({ datasetId, columns: p.columns, rows: p.rows });
      })
      .catch(err => {
        console.error(err);
        if (isSubscribed) setFailedDatasetId(datasetId);
      });
    return () => { isSubscribed = false; };
  }, [datasetId]);

  useEffect(() => {
    if (!projectId || !projectSource || projectProfile) return;
    const profileKey = `${projectId}:${datasetId || projectSource.id}`;
    if (profilingKeyRef.current === profileKey) return;
    profilingKeyRef.current = profileKey;
    void triggerProfile(false);
  }, [projectId, projectSource, projectProfile, datasetId, triggerProfile]);

  if (!project || !project.source) {
    return <div className="text-sm text-stone-500">No dataset uploaded.</div>;
  }

  // Show error + retry if profiling failed; otherwise spinner while running
  if (!project.profile) {
    return (
      <div className="max-w-3xl mx-auto py-8 space-y-6">
        {profileError ? (
          <div className="border border-red-200 bg-red-50 rounded-md p-6 text-center space-y-3">
            <AlertTriangle className="w-8 h-8 mx-auto text-red-500" />
            <h2 className="text-base font-semibold text-red-900">Dataset profiling failed</h2>
            <p className="text-xs text-red-700">{profileError}</p>
            <button
              type="button"
              onClick={() => void triggerProfile(true)}
              disabled={isProfiling}
              className="text-xs px-3.5 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800 disabled:opacity-50"
            >
              Retry Profiling
            </button>
          </div>
        ) : (
          <div className="text-center space-y-3">
            <Loader2 className="w-8 h-8 mx-auto text-stone-400 animate-spin" />
            <h2 className="text-lg font-semibold">Profiling your dataset…</h2>
            <p className="text-sm text-stone-500">AutoSage is analyzing schema, types, quality, and detecting target candidates.</p>
          </div>
        )}
      </div>
    );
  }

  const profile = project.profile;

  return (
    <div className="space-y-6 max-w-6xl">
      {/* Quality banner */}
      <QualityBanner profile={profile} />

      {/* Overview stats */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Rows" value={profile.rowCount.toLocaleString()} />
        <StatCard label="Columns" value={profile.colCount.toString()} />
        <StatCard label="Completeness" value={`${(profile.overallCompleteness * 100).toFixed(1)}%`} />
        <StatCard label="Memory" value={formatBytes(profile.memoryBytes)} />
      </div>

      {/* Issue cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <IssueCard label="Missing cells" value={profile.totalNullCells} severity={profile.totalNullCells > 0 ? "warning" : "ok"} />
        <IssueCard label="Duplicate rows" value={profile.duplicateRowCount} severity={profile.duplicateRowCount > 0 ? "warning" : "ok"} />
        <IssueCard label="Duplicate cols" value={profile.duplicateColumnCount} severity={profile.duplicateColumnCount > 0 ? "warning" : "ok"} />
        <IssueCard label="Constant cols" value={profile.columns.filter(c => c.isConstant).length} severity={profile.columns.filter(c => c.isConstant).length > 0 ? "warning" : "ok"} />
      </div>

      {/* Detection */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        <DetectionCard label="Target Column" value={profile.detectedTargetColumn || "Not detected"} />
        <DetectionCard label="Problem Type" value={profile.detectedProblemType || "Unknown"} />
        <DetectionCard label="Primary Key" value={profile.detectedPrimaryKey || "None"} />
      </div>

      {/* Suggested type conversions requiring explicit user approval (F1-F3) */}
      {profile.suggestedTypeConversions && profile.suggestedTypeConversions.length > 0 && (
        <TypeConversionApprovalPanel
          key={datasetId || project.id}
          suggestions={profile.suggestedTypeConversions}
          onApprove={async (conversions) => {
            const res = await approveTypeConversions(conversions);
            if (res) {
              toast.success(`Converted ${res.converted_columns.length} column(s) cleanly`);
            }
          }}
        />
      )}

      {/* Column profiles */}
      <div className="border border-stone-200 rounded-md overflow-hidden">
        <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
          <Table2 className="w-4 h-4 text-stone-500" />
          <span className="text-xs font-medium">Column Profiles ({profile.columns.length})</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-stone-200 text-stone-500 text-left">
                <th className="px-3 py-2 font-medium">Column</th>
                <th className="px-3 py-2 font-medium">Type</th>
                <th className="px-3 py-2 font-medium">Role</th>
                <th className="px-3 py-2 font-medium text-right">Non-null</th>
                <th className="px-3 py-2 font-medium text-right">Unique</th>
                <th className="px-3 py-2 font-medium">Stats / Sample</th>
                <th className="px-3 py-2 font-medium">Issues</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-100">
              {profile.columns.map(c => (
                <tr key={c.name} className="hover:bg-stone-50">
                  <td className="px-3 py-2 font-mono text-stone-900">{c.name}</td>
                  <td className="px-3 py-2">
                    <TypeBadge type={c.type} />
                  </td>
                  <td className="px-3 py-2">
                    <RoleBadge role={c.role} />
                  </td>
                  <td className="px-3 py-2 text-right font-mono">{c.nonNull.toLocaleString()}</td>
                  <td className="px-3 py-2 text-right font-mono">{c.uniqueCount.toLocaleString()}</td>
                  <td className="px-3 py-2 max-w-xs">
                    {c.type === "integer" || c.type === "float" ? (
                      <div className="text-[10px] text-stone-500 space-y-0.5">
                        <div>min: {c.min?.toFixed?.(2) ?? c.min}</div>
                        <div>max: {c.max?.toFixed?.(2) ?? c.max}</div>
                        <div>mean: {c.mean?.toFixed?.(2) ?? c.mean}</div>
                      </div>
                    ) : c.type === "categorical" && c.topValues ? (
                      <div className="text-[10px] text-stone-500 truncate">
                        {c.topValues.slice(0, 3).map(v => v.value).join(" · ")}
                      </div>
                    ) : c.type === "datetime" ? (
                      <div className="text-[10px] text-stone-500">
                        <div>min: {c.minDate}</div>
                        <div>max: {c.maxDate}</div>
                      </div>
                    ) : (
                      <div className="text-[10px] text-stone-500 truncate">
                        {c.sample.slice(0, 3).map(v => String(v)).join(", ")}
                      </div>
                    )}
                  </td>
                  <td className="px-3 py-2">
                    {c.issues.length === 0 ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
                    ) : (
                      <div className="flex flex-col gap-0.5">
                        {c.issues.map((iss, i) => (
                          <span key={i} className="text-[10px] text-amber-600 flex items-center gap-0.5">
                            <AlertTriangle className="w-2.5 h-2.5" />
                            {iss}
                          </span>
                        ))}
                      </div>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Data preview */}
      {loadingPreview ? (
        <div className="text-xs text-stone-400 flex items-center gap-2">
          <Loader2 className="w-3 h-3 animate-spin" /> Loading data preview…
        </div>
      ) : preview && preview.rows.length > 0 ? (
        <div className="border border-stone-200 rounded-md overflow-hidden">
          <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
            <FileText className="w-4 h-4 text-stone-500" />
            <span className="text-xs font-medium">Raw Data Preview (first {preview.rows.length} rows)</span>
          </div>
          <div className="overflow-x-auto max-h-96 overflow-y-auto">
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

function TypeConversionApprovalPanel({
  suggestions,
  onApprove,
}: {
  suggestions: SuggestedTypeConversion[];
  onApprove: (conversions: api.ApprovedTypeConversionInput[]) => Promise<void>;
}) {
  const [selectedCols, setSelectedCols] = useState<Record<string, boolean>>({});
  const [targetTypes, setTargetTypes] = useState<Record<string, SuggestedTypeConversion["suggestedType"]>>({});
  const [dateFormats, setDateFormats] = useState<Record<string, string>>({});
  const [allowNullInvalid, setAllowNullInvalid] = useState<Record<string, boolean>>({});
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const chosenCols = suggestions.filter(s => Boolean(selectedCols[s.column]));
  const missingAmbiguousDateFormat = chosenCols.some(s => {
    const t = targetTypes[s.column] || s.suggestedType;
    if (t !== "datetime") return false;
    const fmt = dateFormats[s.column] !== undefined ? dateFormats[s.column] : (s.suggestedFormat || "");
    return !fmt;
  });

  const handleSubmit = async () => {
    if (chosenCols.length === 0 || missingAmbiguousDateFormat) return;
    setErrorMsg(null);
    setSubmitting(true);
    try {
      const payload: api.ApprovedTypeConversionInput[] = chosenCols.map(s => {
        const targetType = targetTypes[s.column] || s.suggestedType;
        const fmt = targetType === "datetime"
          ? (dateFormats[s.column] !== undefined ? dateFormats[s.column] : (s.suggestedFormat || ""))
          : undefined;
        return {
          column: s.column,
          target_type: targetType,
          date_format: fmt || undefined,
          on_error: allowNullInvalid[s.column] ? "null" : "fail",
        };
      });
      await onApprove(payload);
      setSelectedCols({});
    } catch (e: any) {
      const msg = e?.message || "Failed to apply type conversions.";
      setErrorMsg(msg);
      toast.error(msg);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="border border-amber-200 bg-amber-50/40 rounded-md p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold text-stone-900">
            Suggested Type Conversions (Approval Required)
          </h3>
          <p className="text-[11px] text-stone-600 mt-0.5">
            Raw values stay as text until you approve conversions. Ambiguous dates and invalid numeric values are never silently altered.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void handleSubmit()}
          disabled={chosenCols.length === 0 || missingAmbiguousDateFormat || submitting}
          className="text-xs px-3 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800 disabled:opacity-50"
        >
          {submitting ? "Converting…" : `Approve & Convert (${chosenCols.length})`}
        </button>
      </div>

      {errorMsg && (
        <div className="text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2">
          {errorMsg}
        </div>
      )}

      <div className="space-y-2">
        {suggestions.map(s => {
          const isChecked = Boolean(selectedCols[s.column]);
          const chosenType = targetTypes[s.column] || s.suggestedType;
          const chosenFormat = dateFormats[s.column] !== undefined ? dateFormats[s.column] : (s.suggestedFormat || "");
          const formatChoices = s.formatOptions.length > 0
            ? Array.from(new Set([...s.formatOptions, "%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "iso_and_dmy", "iso_and_mdy"]))
            : ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "iso_and_dmy", "iso_and_mdy"];

          return (
            <div key={s.column} className="bg-white border border-stone-200 rounded p-3 flex flex-wrap items-center gap-3 text-xs">
              <label className="flex items-center gap-2 min-w-[160px] cursor-pointer">
                <input
                  type="checkbox"
                  checked={isChecked}
                  onChange={e => setSelectedCols(prev => ({ ...prev, [s.column]: e.target.checked }))}
                />
                <span className="font-mono font-medium text-stone-900">{s.column}</span>
              </label>

              <select
                value={chosenType}
                onChange={e =>
                  setTargetTypes(prev => ({
                    ...prev,
                    [s.column]: e.target.value as SuggestedTypeConversion["suggestedType"],
                  }))
                }
                className="px-2 py-1 border border-stone-300 rounded text-xs"
              >
                <option value="integer">integer</option>
                <option value="float">float</option>
                <option value="datetime">datetime</option>
                <option value="boolean">boolean</option>
                <option value="string">string (keep text)</option>
              </select>

              {chosenType === "datetime" && (
                <select
                  value={chosenFormat}
                  onChange={e => setDateFormats(prev => ({ ...prev, [s.column]: e.target.value }))}
                  className="px-2 py-1 border border-stone-300 rounded text-xs"
                >
                  <option value="">Choose date format (required)...</option>
                  {formatChoices.map(fmt => (
                    <option key={fmt} value={fmt}>
                      {fmt === "iso_and_dmy"
                        ? "Mixed ISO + DD/MM/YYYY"
                        : fmt === "iso_and_mdy"
                          ? "Mixed ISO + MM/DD/YYYY"
                          : fmt}
                    </option>
                  ))}
                </select>
              )}

              <div className="flex-1 text-[11px] text-stone-500">
                <span>{s.reason}</span>
                {s.sampleValues.length > 0 && (
                  <span className="ml-2 font-mono text-stone-400">
                    [{s.sampleValues.slice(0, 3).join(", ")}]
                  </span>
                )}
                {s.invalidCount > 0 && (
                  <label className="ml-3 inline-flex items-center gap-1 text-amber-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={Boolean(allowNullInvalid[s.column])}
                      onChange={e =>
                        setAllowNullInvalid(prev => ({ ...prev, [s.column]: e.target.checked }))
                      }
                    />
                    <span>Set {s.invalidCount} invalid ({s.invalidSamples.join(", ")}) to null</span>
                  </label>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function AutoRunProfile({ onMount }: { onMount: () => void }) {
  useEffect(() => {
    const t = setTimeout(() => onMount(), 100);
    return () => clearTimeout(t);
  }, [onMount]);
  return null;
}

function QualityBanner({ profile }: { profile: any }) {
  const score = profile.qualityScore;
  const color = score >= 75 ? "bg-emerald-50 text-emerald-700 border-emerald-200" :
                score >= 50 ? "bg-amber-50 text-amber-700 border-amber-200" :
                "bg-red-50 text-red-700 border-red-200";
  return (
    <div className={cn("border rounded-md p-4 flex items-center gap-4", color)}>
      <div className="flex flex-col items-center">
        <span className="text-3xl font-bold tabular-nums">{score}</span>
        <span className="text-[10px] uppercase tracking-wider opacity-75">/ 100</span>
      </div>
      <div>
        <p className="text-sm font-medium">Dataset Quality Score</p>
        <p className="text-xs opacity-75">
          {score >= 75 ? "High quality — ready for modeling." :
           score >= 50 ? "Moderate quality — some issues to address in Refine stage." :
           "Low quality — significant issues detected. Visit Refine stage."}
        </p>
      </div>
      <ScanLine className="w-6 h-6 ml-auto opacity-50" />
    </div>
  );
}

function StatCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="border border-stone-200 rounded-md p-3">
      <p className="text-[10px] text-stone-500 uppercase tracking-wider">{label}</p>
      <p className="text-lg font-semibold tabular-nums">{value}</p>
    </div>
  );
}

function IssueCard({ label, value, severity }: { label: string; value: number; severity: "ok" | "warning" }) {
  return (
    <div className={cn(
      "border rounded-md p-3",
      severity === "warning" && value > 0 ? "border-amber-200 bg-amber-50/50" : "border-stone-200"
    )}>
      <p className="text-[10px] text-stone-500 uppercase tracking-wider">{label}</p>
      <p className="text-lg font-semibold tabular-nums">{value.toLocaleString()}</p>
    </div>
  );
}

function DetectionCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="border border-stone-200 rounded-md p-3">
      <p className="text-[10px] text-stone-500 uppercase tracking-wider">{label}</p>
      <p className="text-sm font-medium font-mono mt-1">{value}</p>
    </div>
  );
}

function TypeBadge({ type }: { type: string }) {
  const colors: Record<string, string> = {
    integer: "bg-blue-50 text-blue-700",
    float: "bg-blue-50 text-blue-700",
    boolean: "bg-purple-50 text-purple-700",
    datetime: "bg-cyan-50 text-cyan-700",
    categorical: "bg-amber-50 text-amber-700",
    text: "bg-stone-100 text-stone-700",
    id: "bg-rose-50 text-rose-700",
    constant: "bg-stone-100 text-stone-500",
    unknown: "bg-stone-100 text-stone-500",
  };
  return (
    <span className={cn("text-[10px] px-1.5 py-0.5 rounded font-mono", colors[type] || "bg-stone-100")}>
      {type}
    </span>
  );
}

function RoleBadge({ role }: { role: string }) {
  const colors: Record<string, string> = {
    target_candidate: "bg-emerald-100 text-emerald-700",
    feature: "bg-stone-100 text-stone-600",
    id: "bg-rose-100 text-rose-700",
    datetime: "bg-cyan-100 text-cyan-700",
    ignore: "bg-stone-100 text-stone-400",
    free_text: "bg-amber-100 text-amber-700",
  };
  return (
    <span className={cn("text-[10px] px-1.5 py-0.5 rounded", colors[role] || "bg-stone-100")}>
      {role}
    </span>
  );
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
