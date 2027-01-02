"use client";

import { useEffect, useState, useCallback } from "react";
import { useAutoSage } from "@/lib/store";
import * as api from "@/lib/api";
import type { ModelVersionRecord, RegisteredModelRecord } from "@/lib/types";
import { ModelVersionTraceDrawer } from "@/components/workspace/ModelVersionTraceDrawer";
import {
  RefreshCw, Loader2, GitCompareArrows, History, Zap,
  CheckCircle2, ShieldCheck, ArrowUpRight, RotateCcw, AlertTriangle, FileCheck2, Layers, Clock, Play, GitBranch, Pause, Trash2,
} from "lucide-react";
import { toast } from "sonner";

const STAGE_BADGE: Record<string, string> = {
  production: "bg-emerald-100 text-emerald-800 border-emerald-200",
  staging: "bg-amber-100 text-amber-800 border-amber-200",
  draft: "bg-muted text-foreground border-border",
  archived: "bg-muted text-muted-foreground border-border",
};

export function EvolveStage() {
  const {
    currentProjectId,
    projects,
    triggerRetrain,
    registerModelVersion,
    approveModelVersion,
    promoteModelVersion,
    rollbackModelVersion,
    navigateStage,
  } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);

  const [retraining, setRetraining] = useState(false);
  const [selectedArtifactId, setSelectedArtifactId] = useState<string>("");
  const [modelNameInput, setModelNameInput] = useState<string>("");
  const [initialStage, setInitialStage] = useState<"staging" | "draft">("staging");
  const [registering, setRegistering] = useState(false);
  const [busyVersionId, setBusyVersionId] = useState<string | null>(null);
  const [overrideTargetId, setOverrideTargetId] = useState<string | null>(null);
  const [overrideReason, setOverrideReason] = useState<string>("");
  const [inspectedTrace, setInspectedTrace] = useState<{ rm: RegisteredModelRecord; v: ModelVersionRecord } | null>(null);
  const [schedules, setSchedules] = useState<any[]>([]);
  const [schedPsi, setSchedPsi] = useState(0.2);
  const [schedInterval, setSchedInterval] = useState(60);
  const [schedBusy, setSchedBusy] = useState(false);

  const loadSchedules = useCallback(() => {
    if (!currentProjectId) return;
    api.listSchedules(currentProjectId).then(setSchedules).catch(() => {});
  }, [currentProjectId]);

  useEffect(() => {
    loadSchedules();
  }, [loadSchedules]);

  const handleCreateSchedule = async () => {
    if (!currentProjectId) return;
    setSchedBusy(true);
    try {
      await api.createSchedule(currentProjectId, {
        name: `Drift Watch (PSI >= ${schedPsi})`,
        interval_minutes: schedInterval,
        psi_threshold: schedPsi,
        auto_register_staging: true,
      });
      toast.success("Recurring drift-retrain schedule created");
      loadSchedules();
    } catch (e: any) {
      toast.error(e?.message || "Failed to create schedule");
    } finally {
      setSchedBusy(false);
    }
  };

  const handleRunScheduleNow = async (jobId: string) => {
    setSchedBusy(true);
    try {
      const res = await api.runScheduleNow(jobId);
      toast.success(`Schedule executed: ${res.status}`);
      loadSchedules();
    } catch (e: any) {
      toast.error(e?.message || "Failed to run schedule");
    } finally {
      setSchedBusy(false);
    }
  };

  const handleToggleSchedule = async (jobId: string, enabled: boolean) => {
    setSchedBusy(true);
    try {
      await api.updateSchedule(jobId, { enabled });
      toast.success(enabled ? "Schedule enabled" : "Schedule paused");
      loadSchedules();
    } catch (e: any) {
      toast.error(e?.message || "Failed to update schedule");
    } finally {
      setSchedBusy(false);
    }
  };

  const handleDeleteSchedule = async (jobId: string) => {
    setSchedBusy(true);
    try {
      await api.deleteSchedule(jobId);
      toast.success("Schedule deleted");
      loadSchedules();
    } catch (e: any) {
      toast.error(e?.message || "Failed to delete schedule");
    } finally {
      setSchedBusy(false);
    }
  };

  if (!project || !project.trainingRun) {
    return <div className="text-sm text-muted-foreground">Train a model first to manage registry versions and governance gates.</div>;
  }

  const trainedModels = project.trainingRun.models.filter(m => m.status === "trained");
  const bestModel = trainedModels.find(m => m.isBest) || trainedModels[0];
  const activeArtifactId = selectedArtifactId || bestModel?.id || "";

  const registeredModels = project.registeredModels || [];
  const auditLogs = project.auditLogs || [];
  const feedbacks = project.feedbacks || [];

  const evaluatedFeedback = feedbacks.filter(f => f.isCorrect !== null && f.isCorrect !== undefined);
  const feedbackAccuracy = evaluatedFeedback.length > 0
    ? (evaluatedFeedback.filter(f => f.isCorrect).length / evaluatedFeedback.length)
    : null;

  const latestDrift = project.driftReports[0];
  const needsRetrain = latestDrift?.retrainingRecommended;

  const handleRegister = async () => {
    if (!activeArtifactId) return;
    setRegistering(true);
    try {
      const targetName = modelNameInput.trim() || `${project.name} Classifier`;
      await registerModelVersion(activeArtifactId, targetName, initialStage);
      toast.success(`Model registered in ${initialStage.toUpperCase()}`);
    } catch (e: any) {
      toast.error(`Registration failed: ${e?.message || e}`);
    } finally {
      setRegistering(false);
    }
  };

  const handleApprove = async (v: ModelVersionRecord) => {
    setBusyVersionId(v.id);
    try {
      await approveModelVersion(v.id, !v.isApproved, !v.isApproved ? "Approved via Governance UI" : "Approval revoked");
      toast.success(!v.isApproved ? `v${v.version} approved for Production` : `v${v.version} approval revoked`);
    } catch (e: any) {
      toast.error(`Approval update failed: ${e?.message || e}`);
    } finally {
      setBusyVersionId(null);
    }
  };

  const handlePromote = async (v: ModelVersionRecord, targetStage: "draft" | "staging" | "production" | "archived", force = false) => {
    setBusyVersionId(v.id);
    try {
      await promoteModelVersion(v.id, targetStage, force, force ? overrideReason.trim() : undefined);
      setOverrideTargetId(null);
      setOverrideReason("");
      toast.success(`Version v${v.version} moved to ${targetStage.toUpperCase()}`);
    } catch (e: any) {
      const msg = e?.message || String(e);
      if (targetStage === "production" && !force && (msg.includes("approvalGate") || msg.includes("overfitGate") || msg.includes("blocked"))) {
        setOverrideTargetId(v.id);
        toast.warning("Governance gate blocked promotion — approve first or enter an audited override reason.");
      } else {
        toast.error(`Promotion failed: ${msg}`);
      }
    } finally {
      setBusyVersionId(null);
    }
  };

  const handleRollback = async (v: ModelVersionRecord) => {
    setBusyVersionId(v.id);
    try {
      await rollbackModelVersion(v.id, `Rolled back Production to verified version v${v.version}`);
      toast.success(`Production rolled back to v${v.version}`);
    } catch (e: any) {
      toast.error(`Rollback failed: ${e?.message || e}`);
    } finally {
      setBusyVersionId(null);
    }
  };

  const handleRetrain = async () => {
    setRetraining(true);
    try {
      await triggerRetrain();
      toast.success("Retraining complete — register the challenger version below to compare against Production.");
    } catch (e: any) {
      toast.error(`Retrain failed: ${e?.message || e}`);
    } finally {
      setRetraining(false);
    }
  };

  // Compute Production vs Staging Champions for top comparison cards
  const prodVersions = registeredModels
    .flatMap(rm => rm.versions.map(v => ({ rm, v })))
    .filter(x => x.v.stage === "production");
  const stagingVersions = registeredModels
    .flatMap(rm => rm.versions.map(v => ({ rm, v })))
    .filter(x => x.v.stage === "staging");

  return (
    <div className="space-y-6 max-w-6xl">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="workspace-title flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 text-primary" />
            Model Governance, Registry & Evolution
          </h2>
          <p className="text-sm text-muted-foreground mt-0.5">
            Promote verified models from Draft → Staging → Production with explicit reviewer gates, feedback telemetry, and rollback.
          </p>
        </div>
        <button
          onClick={handleRetrain}
          disabled={retraining}
          className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1.5 disabled:opacity-50"
        >
          {retraining ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
          {retraining ? "Retraining…" : "Retrain Candidate"}
        </button>
      </div>

      {/* Drift / Retrain Health Banner */}
      <div className={`border rounded-md p-3.5 flex items-center gap-3 ${
        needsRetrain ? "border-red-200 bg-red-50" : "border-emerald-200 bg-emerald-50"
      }`}>
        {needsRetrain ? <Zap className="w-5 h-5 text-red-500 shrink-0" /> : <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0" />}
        <div className="text-xs">
          <p className="font-medium">
            {needsRetrain ? "Drift threshold exceeded — challenger retrain recommended" : "Production health healthy"}
          </p>
          <p className="text-muted-foreground mt-0.5">
            {latestDrift
              ? `Latest drift score: ${latestDrift.overallDriftScore.toFixed(4)} (${latestDrift.driftDetected ? "drift detected" : "stable"}). `
              : "No drift alerts recorded. "}
            {feedbackAccuracy !== null
              ? `Live ground-truth accuracy: ${(feedbackAccuracy * 100).toFixed(1)}% across ${evaluatedFeedback.length} evaluated predictions.`
              : "Record ground-truth actuals in Deploy → Prediction Logs or via Python SDK to track live production accuracy."}
          </p>
        </div>
      </div>

      {/* Environment Summary: Production vs Staging Champion/Challenger */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="bi-card p-4 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold uppercase tracking-wider text-emerald-700">Production Champion</span>
            <span className="text-[13px] px-2 py-0.5 rounded bg-emerald-100 text-emerald-800 font-mono">stage=production</span>
          </div>
          {prodVersions.length === 0 ? (
            <p className="text-xs text-muted-foreground py-2">No model promoted to Production yet.</p>
          ) : (
            prodVersions.map(({ rm, v }) => {
              const metric = v.modelCard?.primaryMetric || "accuracy";
              const score = v.metrics?.[metric] ?? v.modelCard?.testScore ?? 0;
              return (
                <div key={v.id} className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold">{rm.name} <span className="font-mono text-muted-foreground">v{v.version}</span></span>
                    <span className="font-mono text-sm font-bold text-emerald-700">{metric}: {Number(score).toFixed(4)}</span>
                  </div>
                  <p className="text-[13px] text-muted-foreground">
                    {v.algorithm} ({v.framework}) · Approved by {v.approvedBy || "override"}
                  </p>
                </div>
              );
            })
          )}
        </div>

        <div className="bi-card p-4 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold uppercase tracking-wider text-amber-700">Staging Challenger</span>
            <span className="text-[13px] px-2 py-0.5 rounded bg-amber-100 text-amber-800 font-mono">stage=staging</span>
          </div>
          {stagingVersions.length === 0 ? (
            <p className="text-xs text-muted-foreground py-2">No challenger currently in Staging.</p>
          ) : (
            stagingVersions.map(({ rm, v }) => {
              const metric = v.modelCard?.primaryMetric || "accuracy";
              const score = v.metrics?.[metric] ?? v.modelCard?.testScore ?? 0;
              return (
                <div key={v.id} className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold">{rm.name} <span className="font-mono text-muted-foreground">v{v.version}</span></span>
                    <span className="font-mono text-sm font-bold text-amber-700">{metric}: {Number(score).toFixed(4)}</span>
                  </div>
                  <p className="text-[13px] text-muted-foreground">
                    {v.algorithm} ({v.framework}) · {v.isApproved ? "Approved for Prod" : "Awaiting reviewer approval"}
                  </p>
                  <button
                    onClick={() => navigateStage("deploy")}
                    className="text-[13px] text-amber-800 underline hover:text-amber-950 font-medium"
                  >
                    Open Deploy & Shadow Compare →
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Register Trained Model into Registry */}
      <div className="bi-card p-4 space-y-3">
        <div className="flex items-center gap-2">
          <Layers className="w-4 h-4 text-primary" />
          <h3 className="workspace-heading text-foreground">Register Model Version</h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 items-end">
          <div>
            <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Trained artifact</label>
            <select
              value={activeArtifactId}
              onChange={e => setSelectedArtifactId(e.target.value)}
              className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5 bg-white"
            >
              {trainedModels.map(m => (
                <option key={m.id} value={m.id}>
                  {m.name} {m.isBest ? "(best)" : ""} — {m.testScore.toFixed(4)}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Registered model name</label>
            <input
              type="text"
              value={modelNameInput}
              onChange={e => setModelNameInput(e.target.value)}
              placeholder={`${project.name} Classifier`}
              className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5"
            />
          </div>
          <div>
            <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Initial stage</label>
            <select
              value={initialStage}
              onChange={e => setInitialStage(e.target.value as "staging" | "draft")}
              className="w-full text-xs px-2 py-1.5 border border-border rounded mt-0.5 bg-white"
            >
              <option value="staging">Staging (activates Staging endpoint)</option>
              <option value="draft">Draft (card & review only)</option>
            </select>
          </div>
          <button
            onClick={handleRegister}
            disabled={registering || !activeArtifactId}
            className="text-xs px-3 py-1.5 bg-primary text-white rounded hover:bg-primary/90 flex items-center justify-center gap-1.5 disabled:opacity-50 h-8"
          >
            {registering ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileCheck2 className="w-3.5 h-3.5" />}
            Register Version
          </button>
        </div>
      </div>

      {/* Registered Models & Promotion Gates */}
      <div className="space-y-4">
        {registeredModels.length === 0 ? (
          <div className="bi-card p-6 text-center text-xs text-muted-foreground">
            No registered models yet. Register your best trained model above to enforce Staging → Production gates.
          </div>
        ) : (
          registeredModels.map(rm => (
            <div key={rm.id} className="bi-card overflow-hidden">
              <div className="bg-muted px-4 py-2.5 border-b border-border flex items-center gap-2">
                <GitCompareArrows className="w-4 h-4 text-muted-foreground" />
                <span className="text-xs font-semibold">{rm.name}</span>
                <span className="text-[13px] px-1.5 py-0.5 bg-white border border-border rounded font-mono text-muted-foreground">
                  {rm.modelType}
                </span>
                <span className="text-[13px] text-muted-foreground ml-auto">{rm.versions.length} version(s)</span>
              </div>
              <div className="divide-y divide-border">
                {rm.versions.map(v => {
                  const metric = v.modelCard?.primaryMetric || "accuracy";
                  const primaryVal = v.metrics?.[metric] ?? v.modelCard?.testScore ?? 0;
                  const isOverfit = Boolean(v.modelCard?.isOverfit);
                  const isBusy = busyVersionId === v.id;
                  return (
                    <div key={v.id} className="p-4 space-y-2.5">
                      <div className="flex items-center gap-2.5 flex-wrap">
                        <span className="font-mono text-xs font-semibold">v{v.version}</span>
                        <span className={`text-[13px] px-2 py-0.5 rounded border uppercase font-semibold ${STAGE_BADGE[v.stage] || STAGE_BADGE.draft}`}>
                          {v.stage}
                        </span>
                        <span className="text-xs font-medium">{v.algorithm}</span>
                        <span className="text-[13px] px-1.5 py-0.5 bg-muted text-muted-foreground rounded font-mono">{v.framework}</span>
                        <span className="text-xs font-mono text-foreground ml-auto">
                          {metric}: <strong>{Number(primaryVal).toFixed(4)}</strong>
                        </span>
                      </div>

                      {/* Governance Gate Status Chips */}
                      <div className="flex flex-wrap items-center gap-2 text-[13px]">
                        <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded ${
                          v.isApproved ? "bg-emerald-50 text-emerald-700 border border-emerald-200" : "bg-amber-50 text-amber-700 border border-amber-200"
                        }`}>
                          {v.isApproved ? <CheckCircle2 className="w-3 h-3" /> : <AlertTriangle className="w-3 h-3" />}
                          {v.isApproved ? `Approved by ${v.approvedBy || "reviewer"}` : "Approval gate pending"}
                        </span>
                        <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded ${
                          !isOverfit ? "bg-emerald-50 text-emerald-700 border border-emerald-200" : "bg-red-50 text-red-700 border border-red-200"
                        }`}>
                          {!isOverfit ? "Healthy fit check" : "Overfit flag warning"}
                        </span>
                        {v.modelCard?.cvScore != null && (
                          <span className="text-muted-foreground font-mono">
                            CV: {Number(v.modelCard.cvScore).toFixed(4)} · Features: {v.modelCard.featureCount ?? 0}
                          </span>
                        )}
                      </div>

                      {/* Action Buttons */}
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          onClick={() => setInspectedTrace({ rm, v })}
                          className="text-[13px] px-2.5 py-1 border border-primary/40 bg-accent text-primary rounded hover:bg-accent flex items-center gap-1"
                        >
                          <GitBranch className="w-3 h-3" /> Inspect Trace
                        </button>

                        <button
                          onClick={() => handleApprove(v)}
                          disabled={isBusy}
                          className="text-[13px] px-2.5 py-1 border border-border rounded hover:bg-muted disabled:opacity-50"
                        >
                          {v.isApproved ? "Revoke Approval" : "Approve Version"}
                        </button>

                        {v.stage !== "staging" && v.stage !== "production" && (
                          <button
                            onClick={() => handlePromote(v, "staging")}
                            disabled={isBusy}
                            className="text-[13px] px-2.5 py-1 border border-amber-300 bg-amber-50 text-amber-800 rounded hover:bg-amber-100 flex items-center gap-1 disabled:opacity-50"
                          >
                            <ArrowUpRight className="w-3 h-3" /> Promote → Staging
                          </button>
                        )}

                        {v.stage !== "production" && (
                          <button
                            onClick={() => handlePromote(v, "production", false)}
                            disabled={isBusy}
                            className="text-[13px] px-2.5 py-1 bg-emerald-600 text-white rounded hover:bg-emerald-700 flex items-center gap-1 disabled:opacity-50"
                          >
                            <ArrowUpRight className="w-3 h-3" /> Promote → Production
                          </button>
                        )}

                        {v.stage === "archived" && (
                          <button
                            onClick={() => handleRollback(v)}
                            disabled={isBusy}
                            className="text-[13px] px-2.5 py-1 border border-primary/40 bg-accent text-primary rounded hover:bg-accent flex items-center gap-1 disabled:opacity-50"
                          >
                            <RotateCcw className="w-3 h-3" /> Rollback to Prod
                          </button>
                        )}

                        {v.stage !== "archived" && (
                          <button
                            onClick={() => handlePromote(v, "archived")}
                            disabled={isBusy}
                            className="text-[13px] px-2 py-1 text-muted-foreground hover:text-foreground ml-auto"
                          >
                            Archive
                          </button>
                        )}
                      </div>

                      {/* Audited Override Prompt when gate blocks Production */}
                      {overrideTargetId === v.id && (
                        <div className="p-3 bg-amber-50 border border-amber-200 rounded space-y-2 text-xs">
                          <p className="font-medium text-amber-900">
                            Production promotion gate blocked this version (approve first, or provide an audited override reason):
                          </p>
                          <div className="flex gap-2">
                            <input
                              type="text"
                              value={overrideReason}
                              onChange={e => setOverrideReason(e.target.value)}
                              placeholder="Document business override reason..."
                              className="flex-1 px-2 py-1 border border-amber-300 rounded bg-white text-xs"
                            />
                            <button
                              disabled={!overrideReason.trim() || isBusy}
                              onClick={() => handlePromote(v, "production", true)}
                              className="px-3 py-1 bg-amber-700 text-white rounded hover:bg-amber-800 disabled:opacity-40"
                            >
                              Force Promote (Audited)
                            </button>
                            <button
                              onClick={() => { setOverrideTargetId(null); setOverrideReason(""); }}
                              className="px-2 py-1 text-muted-foreground hover:text-foreground"
                            >
                              Cancel
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          ))
        )}
      </div>

      {/* Recurring Drift-Retrain Scheduler (Task 3.4) */}
      <div className="bi-card p-4 space-y-3">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center gap-2">
            <Clock className="w-4 h-4 text-primary" />
            <div>
              <h3 className="workspace-heading text-foreground">Automated Drift & Retrain Scheduler (ml-worker)</h3>
              <p className="text-[13px] text-muted-foreground">Periodically checks PSI drift and auto-registers retrained challengers in Staging when threshold is exceeded.</p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <label className="text-[13px] text-muted-foreground">PSI ≥</label>
            <input
              type="number"
              step={0.05}
              min={0.05}
              max={2}
              value={schedPsi}
              onChange={e => setSchedPsi(parseFloat(e.target.value) || 0.2)}
              className="w-16 px-2 py-1 border border-border rounded text-xs"
            />
            <label className="text-[13px] text-muted-foreground">Every (min)</label>
            <input
              type="number"
              min={1}
              value={schedInterval}
              onChange={e => setSchedInterval(parseInt(e.target.value) || 60)}
              className="w-16 px-2 py-1 border border-border rounded text-xs"
            />
            <button
              onClick={handleCreateSchedule}
              disabled={schedBusy}
              className="px-3 py-1 bg-primary text-white rounded hover:bg-primary/90 disabled:opacity-50"
            >
              Add Schedule
            </button>
          </div>
        </div>

        {schedules.length > 0 && (
          <div className="divide-y divide-border border border-border rounded">
            {schedules.map(s => (
              <div key={s.id} className="px-3 py-2 text-xs flex items-center gap-3 flex-wrap">
                <span className="font-medium text-foreground">{s.name}</span>
                <span className="font-mono text-[13px] text-muted-foreground">interval={s.intervalMinutes}m · PSI≥{s.psiThreshold}</span>
                {s.lastStatus && (
                  <span className="px-1.5 py-0.5 rounded bg-muted font-mono text-[13px]">{s.lastStatus}</span>
                )}
                <div className="ml-auto flex items-center gap-1.5">
                  <button
                    onClick={() => handleToggleSchedule(s.id, !s.enabled)}
                    disabled={schedBusy}
                    className="text-[13px] px-2 py-1 border border-border rounded hover:bg-muted flex items-center gap-1 disabled:opacity-50"
                  >
                    {s.enabled === false ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
                    {s.enabled === false ? "Enable" : "Pause"}
                  </button>
                  <button
                    onClick={() => handleRunScheduleNow(s.id)}
                    disabled={schedBusy}
                    className="text-[13px] px-2.5 py-1 border border-border rounded hover:bg-muted flex items-center gap-1 disabled:opacity-50"
                  >
                    <Play className="w-3 h-3" /> Run Now
                  </button>
                  <button
                    onClick={() => handleDeleteSchedule(s.id)}
                    disabled={schedBusy}
                    aria-label={`Delete schedule ${s.name}`}
                    className="text-[13px] p-1.5 border border-border rounded hover:bg-red-50 hover:text-red-600 disabled:opacity-50"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Immutable Governance Audit Trail */}
      <div className="bi-card overflow-hidden">
        <div className="bg-muted px-4 py-2 border-b border-border flex items-center gap-2">
          <History className="w-4 h-4 text-muted-foreground" />
          <span className="text-xs font-medium">Governance Audit Trail ({auditLogs.length})</span>
        </div>
        {auditLogs.length === 0 ? (
          <div className="p-4 text-xs text-muted-foreground text-center">No governance events logged yet.</div>
        ) : (
          <div className="divide-y divide-border max-h-72 overflow-y-auto">
            {auditLogs.map(a => (
              <div key={a.id} className="px-4 py-2 text-xs flex items-center gap-3">
                <span className="font-mono text-[13px] text-muted-foreground shrink-0">
                  {new Date(a.createdAt).toLocaleString()}
                </span>
                <span className="px-1.5 py-0.5 rounded bg-muted font-mono text-[13px] text-foreground">
                  {a.action}
                </span>
                <span className="text-muted-foreground">
                  {a.fromStage || "—"} → <strong>{a.toStage || "—"}</strong>
                </span>
                <span className="text-muted-foreground text-[13px] truncate">
                  by {a.actor}
                  {a.details?.version ? ` (v${a.details.version})` : ""}
                  {a.details?.reason ? ` — ${a.details.reason}` : ""}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {inspectedTrace && (
        <ModelVersionTraceDrawer
          project={project}
          registeredModel={inspectedTrace.rm}
          version={inspectedTrace.v}
          onClose={() => setInspectedTrace(null)}
          onNavigateStage={s => navigateStage(s)}
        />
      )}
    </div>
  );
}
