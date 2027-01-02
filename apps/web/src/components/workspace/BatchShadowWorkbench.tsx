"use client";

import { useState } from "react";
import * as api from "@/lib/api";
import type { BatchPredictionResponse, Deployment, Project } from "@/lib/types";
import {
  Layers, Split, Play, Loader2, CheckCircle2, AlertTriangle,
  Gauge, Key, Image as ImageIcon, Plus, Trash2, ArrowRight,
} from "lucide-react";
import { toast } from "sonner";
import { cn } from "@/lib/utils";

interface TrackedBackendDep {
  id: string;
  apiKey: string;
  version: string;
  curlExample: string;
}

interface BatchShadowWorkbenchProps {
  mode: "batch" | "shadow";
  project: Project;
  isVisionModel: boolean;
  backendDeps: TrackedBackendDep[];
  onRefreshProject: () => Promise<void>;
  onNavigateStage?: (stage: "deploy" | "evolve") => void;
}

interface ShadowOutcome {
  target: Deployment;
  prediction: string;
  probability: number | null;
  probabilities?: Record<string, number> | null;
  latencyMs: number;
  boxesCount?: number;
  error?: string;
}

function buildDefaultTabularRecord(project: Project, seedOffset = 0): Record<string, unknown> {
  const rec: Record<string, unknown> = {};
  const cols = project.trainingRun?.featureColumns || [];
  const profileCols = project.profile?.columns || [];

  for (const col of cols) {
    const stat = profileCols.find(c => c.name === col);
    if (stat?.sample && stat.sample.length > 0) {
      const sampleVal = stat.sample[seedOffset % stat.sample.length];
      if (sampleVal !== undefined && sampleVal !== null) {
        rec[col] = sampleVal;
        continue;
      }
    }
    if (stat?.mean !== undefined && stat?.mean !== null) {
      rec[col] = Number((Number(stat.mean) + seedOffset * 0.1).toFixed(3));
    } else if (stat?.topValues && stat.topValues.length > 0) {
      rec[col] = stat.topValues[seedOffset % stat.topValues.length].value;
    } else {
      rec[col] = seedOffset;
    }
  }
  return rec;
}

function buildDefaultBatchPayload(project: Project, count = 3): string {
  const rowCount = project.profile?.rowCount || 0;
  const n = rowCount > 0 ? Math.min(count, rowCount) : count;
  const rows = Array.from({ length: n }, (_, i) => buildDefaultTabularRecord(project, i));
  return JSON.stringify(rows, null, 2);
}

/**
 * BentoML++ vectorized micro-batch inference benchmark and Champion-vs-Challenger
 * shadow comparison workbench for both tabular ML/DL and Vision CNN/YOLO endpoints.
 */
export function BatchShadowWorkbench({
  mode,
  project,
  isVisionModel,
  backendDeps,
  onRefreshProject,
  onNavigateStage,
}: BatchShadowWorkbenchProps) {
  const activeDeployments = project.deployments.filter(d => d.status === "active");

  const resolveApiKey = (dep: Deployment | undefined, manualOverride: string): string => {
    if (manualOverride.trim()) return manualOverride.trim();
    if (!dep) return "";
    return backendDeps.find(b => b.id === dep.id)?.apiKey || dep.apiKey || "";
  };

  // Batch state
  const [selectedBatchDepId, setSelectedBatchDepId] = useState<string>("");
  const [manualKeyOverride, setManualKeyOverride] = useState<string>("");
  const [batchJsonText, setBatchJsonText] = useState<string>(() => buildDefaultBatchPayload(project, 3));
  const [batchFiles, setBatchFiles] = useState<File[]>([]);
  const [runningBatch, setRunningBatch] = useState(false);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);

  // Shadow state
  const prodDefault = activeDeployments.find(d => (d.stage || "production") === "production") || activeDeployments[0];
  const stagingDefault =
    activeDeployments.find(d => d.stage === "staging" && d.id !== prodDefault?.id) ||
    activeDeployments.find(d => d.id !== prodDefault?.id) ||
    prodDefault;

  const [championDepId, setChampionDepId] = useState<string>("");
  const [challengerDepId, setChallengerDepId] = useState<string>("");
  const [shadowJsonText, setShadowJsonText] = useState<string>(() =>
    JSON.stringify(buildDefaultTabularRecord(project, 0), null, 2)
  );
  const [shadowFile, setShadowFile] = useState<File | null>(null);
  const [shadowPreviewUrl, setShadowPreviewUrl] = useState<string | null>(null);
  const [runningShadow, setRunningShadow] = useState(false);
  const [shadowResult, setShadowResult] = useState<{
    champion: ShadowOutcome;
    challenger: ShadowOutcome;
    runAt: string;
  } | null>(null);

  const batchDep =
    activeDeployments.find(d => d.id === selectedBatchDepId) ||
    prodDefault ||
    activeDeployments[0];

  const championDep = activeDeployments.find(d => d.id === championDepId) || prodDefault;
  const challengerDep = activeDeployments.find(d => d.id === challengerDepId) || stagingDefault;

  if (activeDeployments.length === 0) {
    return (
      <div className="border border-border bg-card shadow-xs rounded-md p-6 text-center space-y-2">
        <p className="text-sm font-medium text-foreground">No active deployment available</p>
        <p className="text-xs text-muted-foreground">
          Deploy a trained model in the Deployments tab first to run vectorized micro-batches or Shadow Comparisons.
        </p>
      </div>
    );
  }

  const handleLoadSampleBatch = (rowCount: number) => {
    setBatchJsonText(buildDefaultBatchPayload(project, rowCount));
  };

  const handleRunBatch = async () => {
    if (!batchDep) return;
    const apiKey = resolveApiKey(batchDep, manualKeyOverride);
    if (!apiKey) {
      toast.error("API key not found in session. Paste the deployment API key above.");
      return;
    }

    setRunningBatch(true);
    try {
      let res: BatchPredictionResponse;
      if (isVisionModel) {
        if (batchFiles.length === 0) {
          toast.error("Select 1 to 64 image files for vision micro-batch inference.");
          return;
        }
        res = await api.predictVisionBatch(batchDep.id, apiKey, batchFiles);
      } else {
        let parsed: unknown;
        try {
          parsed = JSON.parse(batchJsonText);
        } catch {
          toast.error("Invalid JSON array for batch records.");
          return;
        }
        const records = Array.isArray(parsed) ? parsed : [parsed];
        if (records.length === 0 || records.length > 500) {
          toast.error("Provide between 1 and 500 JSON records in the batch payload.");
          return;
        }
        res = await api.predictDeploymentBatch(
          batchDep.id,
          apiKey,
          records as Record<string, unknown>[]
        );
      }
      setBatchResult(res);
      await onRefreshProject();
      toast.success(
        `Micro-batch completed: ${res.count} predictions in ${res.batch_latency_ms.toFixed(1)}ms`
      );
    } catch (e: unknown) {
      toast.error(`Batch benchmark failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setRunningBatch(false);
    }
  };

  const invokeSingleShadowTarget = async (
    target: Deployment,
    tabularInput: Record<string, unknown> | null
  ): Promise<ShadowOutcome> => {
    const key = resolveApiKey(target, manualKeyOverride);
    if (!key) {
      return {
        target,
        prediction: "Error",
        probability: null,
        latencyMs: 0,
        error: "Missing API key for this deployment",
      };
    }
    try {
      if (isVisionModel) {
        if (!shadowFile) throw new Error("No image selected");
        const res = await api.predictVisionImage(target.id, key, shadowFile);
        return {
          target,
          prediction: String(res.prediction),
          probability: res.probability ?? null,
          probabilities: res.probabilities,
          latencyMs: res.latency_ms ?? 0,
          boxesCount: res.boxes?.length,
        };
      }
      const res = await api.predict(target.id, key, tabularInput || {});
      return {
        target,
        prediction: String(res.prediction),
        probability: res.probability ?? null,
        probabilities: res.probabilities,
        latencyMs: res.latency_ms ?? 0,
      };
    } catch (err: unknown) {
      return {
        target,
        prediction: "Error",
        probability: null,
        latencyMs: 0,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  };

  const handleRunShadowCompare = async () => {
    if (!championDep || !challengerDep) return;
    let parsedInput: Record<string, unknown> | null = null;
    if (!isVisionModel) {
      try {
        const raw = JSON.parse(shadowJsonText);
        if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
          toast.error("Shadow input must be a single JSON feature object.");
          return;
        }
        parsedInput = raw as Record<string, unknown>;
      } catch {
        toast.error("Invalid JSON input for Shadow Compare.");
        return;
      }
    } else if (!shadowFile) {
      toast.error("Select an image to run Shadow Compare across both Vision endpoints.");
      return;
    }

    setRunningShadow(true);
    try {
      const [champRes, chalRes] = await Promise.all([
        invokeSingleShadowTarget(championDep, parsedInput),
        invokeSingleShadowTarget(challengerDep, parsedInput),
      ]);
      setShadowResult({
        champion: champRes,
        challenger: chalRes,
        runAt: new Date().toISOString(),
      });
      await onRefreshProject();
    } finally {
      setRunningShadow(false);
    }
  };

  if (mode === "batch") {
    return (
      <div className="space-y-4">
        <div className="bi-card p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-primary" />
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-foreground">
                  Vectorized Micro-Batch Benchmark
                </h3>
                <p className="text-[11px] text-muted-foreground">
                  {isVisionModel
                    ? "Evaluate up to 64 images in one vectorized PyTorch batch request with per-item latency telemetry."
                    : "Score up to 500 JSON feature payloads in a single vectorized NumPy/ONNX/PyTorch pass."}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 flex-wrap">
              <select
                value={batchDep?.id || ""}
                onChange={e => setSelectedBatchDepId(e.target.value)}
                className="text-xs px-2.5 py-1.5 border border-border rounded bg-white font-mono"
                aria-label="Target deployment"
              >
                {activeDeployments.map(d => (
                  <option key={d.id} value={d.id}>
                    {d.version} · {d.modelName} ({d.stage || "production"})
                  </option>
                ))}
              </select>

              <button
                onClick={handleRunBatch}
                disabled={runningBatch}
                className="text-xs px-3.5 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1.5 disabled:opacity-50"
              >
                {runningBatch ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                {runningBatch ? "Running Batch…" : "Run Micro-Batch"}
              </button>
            </div>
          </div>

          {!resolveApiKey(batchDep, "") && (
            <div className="flex items-center gap-2 bg-amber-50 border border-amber-200 rounded px-3 py-2">
              <Key className="w-3.5 h-3.5 text-amber-700 shrink-0" />
              <span className="text-[11px] text-amber-800">Bearer key override (for reloaded sessions):</span>
              <input
                type="password"
                value={manualKeyOverride}
                onChange={e => setManualKeyOverride(e.target.value)}
                placeholder="sec_live_..."
                className="text-xs px-2 py-1 border border-amber-300 rounded bg-white font-mono flex-1 max-w-xs"
              />
            </div>
          )}

          {isVisionModel ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-3">
                <label className="text-xs px-3 py-1.5 border border-border rounded hover:bg-muted cursor-pointer inline-flex items-center gap-1.5">
                  <Plus className="w-3.5 h-3.5" />
                  Add Images (max 64)
                  <input
                    type="file"
                    accept="image/*"
                    multiple
                    className="hidden"
                    onChange={e => {
                      const picked = Array.from(e.target.files || []);
                      if (picked.length > 0) {
                        setBatchFiles(prev => [...prev, ...picked].slice(0, 64));
                      }
                      e.target.value = "";
                    }}
                  />
                </label>
                {batchFiles.length > 0 && (
                  <button
                    onClick={() => setBatchFiles([])}
                    className="text-xs text-muted-foreground hover:text-red-600 flex items-center gap-1"
                  >
                    <Trash2 className="w-3 h-3" /> Clear ({batchFiles.length})
                  </button>
                )}
              </div>

              {batchFiles.length === 0 ? (
                <div className="border border-border bg-card shadow-xs rounded-md p-6 text-center text-xs text-muted-foreground">
                  <ImageIcon className="w-6 h-6 mx-auto mb-1.5 text-muted-foreground" />
                  Select multiple images to benchmark batch PyTorch CNN / YOLO throughput.
                </div>
              ) : (
                <div className="flex flex-wrap gap-1.5">
                  {batchFiles.map((f, idx) => (
                    <span
                      key={`${f.name}-${idx}`}
                      className="text-[11px] px-2 py-1 bg-muted border border-border rounded font-mono flex items-center gap-1.5"
                    >
                      {f.name}
                      <button
                        type="button"
                        onClick={() => setBatchFiles(prev => prev.filter((_, i) => i !== idx))}
                        className="text-muted-foreground hover:text-foreground"
                        aria-label={`Remove ${f.name}`}
                      >
                        ×
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-[10px] text-muted-foreground uppercase tracking-wider">
                  Batch Input Records (JSON Array)
                </label>
                <div className="flex items-center gap-1.5">
                  {[3, 10, 25].map(n => (
                    <button
                      key={n}
                      type="button"
                      onClick={() => handleLoadSampleBatch(n)}
                      className="text-[10px] px-2 py-0.5 border border-border rounded hover:bg-muted text-muted-foreground flex items-center gap-1"
                    >
                      <Layers className="w-2.5 h-2.5" /> {n} rows
                    </button>
                  ))}
                </div>
              </div>
              <textarea
                value={batchJsonText}
                onChange={e => setBatchJsonText(e.target.value)}
                rows={9}
                className="w-full text-xs font-mono p-3 border border-border rounded bg-muted"
              />
            </div>
          )}
        </div>

        {/* Batch Results & Throughput Telemetry */}
        {batchResult && (
          <div className="bi-card p-4 space-y-4">
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <div className="p-3 rounded bg-muted border border-border">
                <span className="text-[10px] text-muted-foreground uppercase tracking-wider">Items Scored</span>
                <p className="text-lg font-mono font-semibold text-foreground">{batchResult.count}</p>
              </div>
              <div className="p-3 rounded bg-emerald-50 border border-emerald-200">
                <span className="text-[10px] text-emerald-700 uppercase tracking-wider">Batch Wall Time</span>
                <p className="text-lg font-mono font-semibold text-emerald-800">
                  {batchResult.batch_latency_ms.toFixed(2)} ms
                </p>
              </div>
              <div className="p-3 rounded bg-accent border border-primary/40">
                <span className="text-[10px] text-primary uppercase tracking-wider">Per-Item Latency</span>
                <p className="text-lg font-mono font-semibold text-primary">
                  {batchResult.per_item_latency_ms.toFixed(2)} ms
                </p>
              </div>
              <div className="p-3 rounded bg-muted border border-border">
                <span className="text-[10px] text-muted-foreground uppercase tracking-wider flex items-center gap-1">
                  <Gauge className="w-3 h-3" /> Throughput
                </span>
                <p className="text-lg font-mono font-semibold text-foreground">
                  {batchResult.batch_latency_ms > 0
                    ? `${Math.round((batchResult.count / batchResult.batch_latency_ms) * 1000)} req/s`
                    : "—"}
                </p>
              </div>
            </div>

            <div className="border border-border rounded overflow-hidden">
              <table className="w-full text-xs">
                <thead className="bg-muted border-b border-border text-muted-foreground">
                  <tr>
                    <th className="text-left px-3 py-2">#</th>
                    {isVisionModel && <th className="text-left px-3 py-2">Image</th>}
                    <th className="text-left px-3 py-2">Prediction</th>
                    <th className="text-right px-3 py-2">Confidence</th>
                    {isVisionModel && <th className="text-right px-3 py-2">YOLO Boxes</th>}
                    <th className="text-right px-3 py-2">Prediction ID</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {batchResult.predictions.map(item => (
                    <tr key={`${item.index}-${item.prediction_id}`} className="hover:bg-muted">
                      <td className="px-3 py-1.5 font-mono text-muted-foreground">{item.index + 1}</td>
                      {isVisionModel && (
                        <td className="px-3 py-1.5 font-mono text-foreground">{item.filename || "image"}</td>
                      )}
                      <td className="px-3 py-1.5 font-mono font-semibold text-foreground">
                        {String(item.prediction)}
                      </td>
                      <td className="px-3 py-1.5 font-mono text-right text-foreground">
                        {item.probability !== undefined && item.probability !== null
                          ? `${(item.probability * 100).toFixed(1)}%`
                          : "—"}
                      </td>
                      {isVisionModel && (
                        <td className="px-3 py-1.5 font-mono text-right text-muted-foreground">
                          {item.boxes ? `${item.boxes.length} box(es)` : "—"}
                        </td>
                      )}
                      <td className="px-3 py-1.5 font-mono text-right text-[10px] text-muted-foreground">
                        {item.prediction_id.slice(0, 8)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    );
  }

  // SHADOW COMPARE MODE (Production Champion vs Staging Challenger)
  const sameDeploymentSelected = championDep?.id === challengerDep?.id;
  const agree =
    shadowResult &&
    !shadowResult.champion.error &&
    !shadowResult.challenger.error &&
    shadowResult.champion.prediction === shadowResult.challenger.prediction;
  const probDelta =
    shadowResult &&
    shadowResult.champion.probability !== null &&
    shadowResult.challenger.probability !== null
      ? shadowResult.challenger.probability - shadowResult.champion.probability
      : null;
  const latencyDelta =
    shadowResult && !shadowResult.champion.error && !shadowResult.challenger.error
      ? shadowResult.challenger.latencyMs - shadowResult.champion.latencyMs
      : null;

  return (
    <div className="space-y-4">
      <div className="bi-card p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Split className="w-4 h-4 text-amber-600" />
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-foreground">
                Shadow Champion vs Challenger Compare
              </h3>
              <p className="text-[11px] text-muted-foreground">
                Replay identical requests side-by-side against Production and Staging endpoints to verify output parity and latency before promotion.
              </p>
            </div>
          </div>

          <button
            onClick={handleRunShadowCompare}
            disabled={runningShadow}
            className="text-xs px-3.5 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1.5 disabled:opacity-50"
          >
            {runningShadow ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {runningShadow ? "Shadow Running…" : "Run Shadow Compare"}
          </button>
        </div>

        {activeDeployments.length < 2 && (
          <div className="p-3 bg-amber-50 border border-amber-200 rounded text-xs text-amber-900 flex flex-wrap items-center justify-between gap-2">
            <span>
              Only 1 active deployment exists. Deploy a second candidate to <strong className="font-mono">stage=staging</strong> (above or via Evolve Registry) to shadow-test two distinct versions side-by-side.
            </span>
            {onNavigateStage && (
              <button
                type="button"
                onClick={() => onNavigateStage("evolve")}
                className="text-[11px] px-2.5 py-1 bg-white border border-amber-300 rounded hover:bg-amber-100 flex items-center gap-1 font-medium"
              >
                Open Evolve Registry <ArrowRight className="w-3 h-3" />
              </button>
            )}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="p-3 rounded border border-emerald-200 bg-emerald-50/40 space-y-1">
            <label className="text-[10px] font-semibold uppercase tracking-wider text-emerald-700">
              Champion Endpoint (Production)
            </label>
            <select
              value={championDep?.id || ""}
              onChange={e => setChampionDepId(e.target.value)}
              className="w-full text-xs px-2 py-1.5 border border-emerald-300 rounded bg-white font-mono"
            >
              {activeDeployments.map(d => (
                <option key={d.id} value={d.id}>
                  {d.version} · {d.modelName} [{d.stage || "production"}]
                </option>
              ))}
            </select>
          </div>

          <div className="p-3 rounded border border-amber-200 bg-amber-50/40 space-y-1">
            <label className="text-[10px] font-semibold uppercase tracking-wider text-amber-700">
              Challenger Endpoint (Staging)
            </label>
            <select
              value={challengerDep?.id || ""}
              onChange={e => setChallengerDepId(e.target.value)}
              className="w-full text-xs px-2 py-1.5 border border-amber-300 rounded bg-white font-mono"
            >
              {activeDeployments.map(d => (
                <option key={d.id} value={d.id}>
                  {d.version} · {d.modelName} [{d.stage || "production"}]
                </option>
              ))}
            </select>
          </div>
        </div>

        {isVisionModel ? (
          <div className="flex items-center gap-4">
            <label className="text-xs px-3 py-1.5 border border-border rounded hover:bg-muted cursor-pointer inline-flex items-center gap-1.5">
              <ImageIcon className="w-3.5 h-3.5" />
              {shadowFile ? shadowFile.name : "Select Image for Shadow Test"}
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={e => {
                  const f = e.target.files?.[0] || null;
                  setShadowFile(f);
                  if (shadowPreviewUrl) URL.revokeObjectURL(shadowPreviewUrl);
                  setShadowPreviewUrl(f ? URL.createObjectURL(f) : null);
                }}
              />
            </label>
            {shadowPreviewUrl && (
              /* eslint-disable-next-line @next/next/no-img-element */
              <img
                src={shadowPreviewUrl}
                alt="Shadow target"
                className="w-16 h-16 object-contain rounded border border-border bg-muted"
              />
            )}
          </div>
        ) : (
          <div className="space-y-1.5">
            <label className="text-[10px] text-muted-foreground uppercase tracking-wider">
              Shared Feature Payload (JSON)
            </label>
            <textarea
              value={shadowJsonText}
              onChange={e => setShadowJsonText(e.target.value)}
              rows={6}
              className="w-full text-xs font-mono p-3 border border-border rounded bg-muted"
            />
          </div>
        )}
      </div>

      {shadowResult && (
        <div className="bi-card p-4 space-y-4">
          <div className={cn(
            "p-3 rounded border flex flex-wrap items-center justify-between gap-2 text-xs",
            sameDeploymentSelected
              ? "bg-muted border-border text-foreground"
              : agree
              ? "bg-emerald-50 border-emerald-200 text-emerald-900"
              : "bg-amber-50 border-amber-200 text-amber-900"
          )}>
            <div className="flex items-center gap-2 font-medium">
              {agree ? (
                <CheckCircle2 className="w-4 h-4 text-emerald-600" />
              ) : (
                <AlertTriangle className="w-4 h-4 text-amber-600" />
              )}
              {sameDeploymentSelected
                ? "Self-consistency check passed (Champion == Challenger deployment selected)."
                : agree
                ? "Output parity verified: Staging Challenger agrees with Production Champion."
                : "Divergence detected: Staging Challenger output differs from Production Champion."}
            </div>

            <div className="flex items-center gap-3 font-mono text-[11px]">
              {probDelta !== null && (
                <span>
                  Confidence Δ: {probDelta >= 0 ? "+" : ""}
                  {(probDelta * 100).toFixed(2)}%
                </span>
              )}
              {latencyDelta !== null && (
                <span>
                  Latency Δ: {latencyDelta >= 0 ? "+" : ""}
                  {latencyDelta.toFixed(2)}ms
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {[
              { role: "Champion (Production)", data: shadowResult.champion, accent: "border-emerald-200" },
              { role: "Challenger (Staging)", data: shadowResult.challenger, accent: "border-amber-200" },
            ].map(card => (
              <div key={card.role} className={cn("p-3 rounded border space-y-2", card.accent)}>
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-foreground">{card.role}</span>
                  <span className="font-mono text-[11px] text-muted-foreground">
                    {card.data.target.version} · {card.data.target.modelName}
                  </span>
                </div>
                {card.data.error ? (
                  <p className="text-xs text-red-600">{card.data.error}</p>
                ) : (
                  <div className="flex items-baseline justify-between">
                    <div>
                      <span className="text-[10px] uppercase tracking-wider text-muted-foreground block">
                        Prediction
                      </span>
                      <span className="text-xl font-mono font-bold text-foreground">
                        {card.data.prediction}
                      </span>
                    </div>
                    <div className="text-right font-mono text-xs space-y-0.5">
                      {card.data.probability !== null && (
                        <div className="text-foreground">
                          Conf: {(card.data.probability * 100).toFixed(1)}%
                        </div>
                      )}
                      <div className="text-muted-foreground">{card.data.latencyMs.toFixed(2)} ms</div>
                      {card.data.boxesCount !== undefined && (
                        <div className="text-muted-foreground">{card.data.boxesCount} detections</div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
