"use client";

import type { ModelVersionRecord, Project, RegisteredModelRecord } from "@/lib/types";
import {
  X, GitBranch, Cpu, Rocket, ShieldCheck, CheckCircle2,
  AlertTriangle, History, ArrowRight,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";

interface ModelVersionTraceDrawerProps {
  project: Project;
  registeredModel: RegisteredModelRecord;
  version: ModelVersionRecord;
  onClose: () => void;
  onNavigateStage: (stage: "train" | "interpret" | "deploy" | "monitor" | "evolve") => void;
  onOpenLineage?: () => void;
}

const STAGE_STYLE: Record<string, string> = {
  production: "bg-emerald-100 text-emerald-800 border-emerald-200",
  staging: "bg-amber-100 text-amber-800 border-amber-200",
  draft: "bg-slate-100 text-slate-700 border-slate-200",
  archived: "bg-stone-100 text-stone-500 border-stone-200",
};

/**
 * Full-lineage ancestry drawer connecting a registered Model Version backwards
 * to its source dataset & training run and forwards to live deployment latency,
 * ground-truth feedback accuracy, and immutable governance audit events.
 */
export function ModelVersionTraceDrawer({
  project,
  registeredModel,
  version,
  onClose,
  onNavigateStage,
  onOpenLineage,
}: ModelVersionTraceDrawerProps) {
  const allRuns = [
    ...(project.trainingRuns || []),
    ...(project.trainingRun && !(project.trainingRuns || []).some(r => r.id === project.trainingRun?.id)
      ? [project.trainingRun]
      : []),
  ];

  const matchedRun =
    allRuns.find(r => r.id === version.trainingRunId) ||
    allRuns.find(r => r.models.some(m => m.id === version.modelArtifactId)) ||
    null;

  const matchedArtifact =
    matchedRun?.models.find(m => m.id === version.modelArtifactId) || null;

  const linkedDeployment =
    project.deployments.find(d => d.id === version.deploymentId) ||
    project.deployments.find(
      d => d.modelId === version.modelArtifactId && d.status === "active"
    ) ||
    null;

  const versionAuditEvents = (project.auditLogs || []).filter(
    entry =>
      entry.entityId === version.id ||
      entry.entityId === registeredModel.id ||
      entry.details?.version_id === version.id
  );

  const depFeedbacks = linkedDeployment
    ? (project.feedbacks || []).filter(f => f.deploymentId === linkedDeployment.id)
    : [];
  const evaluatedFb = depFeedbacks.filter(f => f.isCorrect !== null && f.isCorrect !== undefined);
  const fbCorrect = evaluatedFb.filter(f => f.isCorrect).length;

  const overfitFlag = version.modelCard?.isOverfit ?? version.modelCard?.overfitFlag;
  const computedDelta =
    typeof version.modelCard?.trainScore === "number" && typeof version.modelCard?.testScore === "number"
      ? version.modelCard.trainScore - version.modelCard.testScore
      : undefined;
  const overfitDelta = version.modelCard?.overfitDelta ?? computedDelta;

  return (
    <Sheet open onOpenChange={(open) => { if (!open) onClose(); }}>
      <SheetContent side="right" className="w-full sm:max-w-xl p-0 flex flex-col gap-0 [&>button]:hidden">
        {/* Header */}
        <SheetHeader className="px-5 py-4 border-b border-stone-200 flex-row items-center justify-between bg-stone-50">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <GitBranch className="w-4 h-4 text-indigo-600 shrink-0" />
              <SheetTitle className="text-sm font-semibold text-stone-900 truncate">
                {registeredModel.name} · v{version.version} Ancestry
              </SheetTitle>
              <span
                className={cn(
                  "text-[10px] px-2 py-0.5 rounded border font-mono uppercase",
                  STAGE_STYLE[version.stage] || STAGE_STYLE.draft
                )}
              >
                {version.stage}
              </span>
            </div>
            <p className="text-[11px] text-stone-500 mt-0.5 font-mono truncate">
              version_id={version.id.slice(0, 12)} · {version.algorithm} ({version.framework})
            </p>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded hover:bg-stone-200 text-stone-500 hover:text-stone-900"
            aria-label="Close ancestry drawer"
          >
            <X className="w-4 h-4" />
          </button>
        </SheetHeader>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5 text-xs">
          {/* Dataset & Training Run Upstream */}
          <section className="border border-stone-200 rounded-md p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-stone-500 flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-indigo-600" /> Training Run & Dataset Lineage
              </span>
              {onOpenLineage && (
                <button
                  onClick={() => {
                    onClose();
                    onOpenLineage();
                  }}
                  className="text-[11px] text-indigo-600 hover:underline flex items-center gap-1"
                >
                  Open Studio DAG <ArrowRight className="w-3 h-3" />
                </button>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2.5 bg-stone-50 p-2.5 rounded border border-stone-100 font-mono text-[11px]">
              <div>
                <span className="text-stone-400 block text-[10px]">Dataset</span>
                <span className="text-stone-800 font-medium">
                  {project.source?.name || project.datasets?.[0]?.name || "—"}
                </span>
              </div>
              <div>
                <span className="text-stone-400 block text-[10px]">Target / Problem</span>
                <span className="text-stone-800 font-medium">
                  {matchedRun
                    ? `${matchedRun.targetColumn} (${matchedRun.problemType})`
                    : registeredModel.modelType}
                </span>
              </div>
              <div>
                <span className="text-stone-400 block text-[10px]">Training Run</span>
                <span className="text-stone-800">
                  {matchedRun
                    ? `${matchedRun.id.slice(0, 10)}${matchedRun.durationMs ? ` · ${(matchedRun.durationMs / 1000).toFixed(1)}s` : ""}`
                    : version.trainingRunId?.slice(0, 10) || "—"}
                </span>
              </div>
              <div>
                <span className="text-stone-400 block text-[10px]">CV / Validation</span>
                <span className="text-stone-800">
                  {matchedArtifact
                    ? `${matchedArtifact.cvScore.toFixed(4)} ± ${matchedArtifact.cvStd.toFixed(4)}`
                    : "—"}
                </span>
              </div>
            </div>

            {Object.keys(version.metrics || {}).length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {Object.entries(version.metrics).map(([k, val]) => (
                  <span
                    key={k}
                    className="px-2 py-0.5 rounded bg-stone-100 border border-stone-200 font-mono text-[11px]"
                  >
                    {k}: <strong>{Number(val).toFixed(4)}</strong>
                  </span>
                ))}
              </div>
            )}

            {Object.keys(version.params || {}).length > 0 && (
              <details className="pt-1">
                <summary className="cursor-pointer text-[11px] text-stone-600 hover:text-stone-900">
                  Hyperparameters & Run Config ({Object.keys(version.params).length} keys)
                </summary>
                <pre className="mt-1.5 text-[10px] font-mono bg-stone-50 border border-stone-200 rounded p-2 overflow-x-auto">
                  {JSON.stringify(version.params, null, 2)}
                </pre>
              </details>
            )}
          </section>

          {/* Governance Gate & Approval */}
          <section className="border border-stone-200 rounded-md p-3.5 space-y-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-stone-500 flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" /> Quality Gate & Reviewer Sign-Off
            </span>
            <div className="grid grid-cols-2 gap-2.5 text-[11px]">
              <div className="p-2 rounded bg-stone-50 border border-stone-100">
                <span className="text-stone-400 block text-[10px]">Approval Status</span>
                <span className={cn("font-medium inline-flex items-center gap-1 mt-0.5", version.isApproved ? "text-emerald-700" : "text-amber-700")}>
                  {version.isApproved ? <CheckCircle2 className="w-3 h-3" /> : <AlertTriangle className="w-3 h-3" />}
                  {version.isApproved ? `Approved by ${version.approvedBy || "reviewer"}` : "Pending Reviewer Approval"}
                </span>
              </div>
              <div className="p-2 rounded bg-stone-50 border border-stone-100">
                <span className="text-stone-400 block text-[10px]">Overfit Check</span>
                <span className="font-mono font-medium text-stone-800 block mt-0.5">
                  {overfitFlag ? `⚠ ${String(overfitFlag)}` : "Clean"}
                  {overfitDelta !== undefined ? ` (Δ ${Number(overfitDelta).toFixed(4)})` : ""}
                </span>
              </div>
            </div>
          </section>

          {/* Linked Deployment Downstream */}
          <section className="border border-stone-200 rounded-md p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-stone-500 flex items-center gap-1.5">
                <Rocket className="w-3.5 h-3.5 text-indigo-600" /> Downstream Serving Endpoint
              </span>
              <button
                onClick={() => {
                  onClose();
                  onNavigateStage("deploy");
                }}
                className="text-[11px] text-indigo-600 hover:underline flex items-center gap-1"
              >
                Open Deploy Stage <ArrowRight className="w-3 h-3" />
              </button>
            </div>

            {linkedDeployment ? (
              <div className="bg-stone-50 border border-stone-100 rounded p-2.5 space-y-1.5 font-mono text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-stone-900">{linkedDeployment.version}</span>
                  <span className="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 text-[10px]">
                    {linkedDeployment.status} · {linkedDeployment.stage || "production"}
                  </span>
                </div>
                <div className="text-stone-500 truncate">{linkedDeployment.endpoint}</div>
                <div className="flex flex-wrap gap-3 text-stone-700 pt-1">
                  <span>Requests: {linkedDeployment.predictionCount}</span>
                  <span>P50 Latency: {linkedDeployment.latencyMsP50.toFixed(1)}ms</span>
                  {evaluatedFb.length > 0 && (
                    <span className="text-emerald-700">
                      Live Accuracy: {((fbCorrect / evaluatedFb.length) * 100).toFixed(1)}% ({fbCorrect}/{evaluatedFb.length})
                    </span>
                  )}
                </div>
              </div>
            ) : (
              <p className="text-[11px] text-stone-400">
                No active deployment bound directly to this version yet. Promote to Staging/Production or deploy from the Deploy stage.
              </p>
            )}
          </section>

          {/* Immutable Audit History */}
          <section className="border border-stone-200 rounded-md p-3.5 space-y-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-stone-500 flex items-center gap-1.5">
              <History className="w-3.5 h-3.5 text-stone-600" /> Scoped Governance Audit Trail ({versionAuditEvents.length})
            </span>
            {versionAuditEvents.length === 0 ? (
              <p className="text-[11px] text-stone-400">No version-specific audit records recorded yet.</p>
            ) : (
              <div className="divide-y divide-stone-100 max-h-56 overflow-y-auto border border-stone-100 rounded">
                {versionAuditEvents.map(ev => (
                  <div key={ev.id} className="px-2.5 py-2 text-[11px] flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <span className="font-mono font-semibold text-stone-800">{ev.action}</span>
                      {(ev.fromStage || ev.toStage) && (
                        <span className="ml-1.5 font-mono text-stone-500">
                          {ev.fromStage || "none"} → {ev.toStage || "none"}
                        </span>
                      )}
                      <span className="block text-[10px] text-stone-400">actor: {ev.actor}</span>
                    </div>
                    <span className="text-[10px] font-mono text-stone-400 shrink-0">
                      {new Date(ev.createdAt).toLocaleString()}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </SheetContent>
    </Sheet>
  );
}
