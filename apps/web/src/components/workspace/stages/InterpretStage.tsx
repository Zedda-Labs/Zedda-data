"use client";

import { useState, useEffect, useRef } from "react";
import { useAutoSage } from "@/lib/store";
import type { ExplainabilityResult, ProblemType } from "@/lib/types";
import { displayScore, finiteScore, recommendedModel, runMetric, modelMetric } from "@/lib/model-evaluation";
import { GitCompareArrows, Loader2, Brain, Zap, Eye, Activity } from "lucide-react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  LineChart, Line, ScatterChart, Scatter, ReferenceLine,
} from "recharts";

export function InterpretStage() {
  const { currentProjectId, projects, runExplainability, selectActiveTrainingRun, navigateStage } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [fetchingModelId, setFetchingModelId] = useState<string | null>(null);
  const [explainError, setExplainError] = useState<string | null>(null);
  const attemptedRef = useRef<Set<string>>(new Set());

  const training = project?.trainingRun;
  const allRuns = project?.trainingRuns?.length ? project.trainingRuns : training ? [training] : [];
  const trainedModels = (training?.models || []).filter(m => m.status === "trained");
  const defaultModelId = (trainedModels.find(m => m.isBest) || trainedModels[0])?.id || "";
  const activeModelId =
    selectedModelId && trainedModels.some(m => m.id === selectedModelId)
      ? selectedModelId
      : defaultModelId;

  // auto-run explainability when model is selected
  useEffect(() => {
    if (!activeModelId || !training) return;
    const existing = project?.explainability?.[activeModelId];
    if (existing || attemptedRef.current.has(activeModelId)) return;
    const model = (training.models || []).find(m => m.id === activeModelId && m.status === "trained");
    if (!model) return;
    attemptedRef.current.add(activeModelId);
    let active = true;
    Promise.resolve()
      .then(async () => {
        if (active) {
          setExplainError(null);
          setFetchingModelId(activeModelId);
        }
        await runExplainability(model.id, model.modelKey, training.problemType);
      })
      .catch((err: any) => {
        if (active) {
          setExplainError(err?.message || "Failed to compute explainability");
        }
      })
      .finally(() => {
        if (active) setFetchingModelId(prev => (prev === activeModelId ? null : prev));
      });
    return () => {
      active = false;
    };
  }, [activeModelId, training, project?.explainability, runExplainability]);

  if (!project || !training) {
    return <div className="text-sm text-muted-foreground">Train a model first.</div>;
  }

  const explainability = project.explainability?.[activeModelId];
  const loading = fetchingModelId === activeModelId && !explainability;

  return (
    <div className="space-y-6 max-w-6xl">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="workspace-title">Model Interpretation</h2>
          <p className="text-sm text-muted-foreground mt-0.5">Understand why your model makes the predictions it does across any experiment run.</p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          {allRuns.length > 1 && (
            <>
              <label className="text-xs text-muted-foreground">Run:</label>
              <select
                value={training.id}
                onChange={e => {
                  selectActiveTrainingRun(e.target.value);
                  setSelectedModelId("");
                }}
                className="text-xs px-2 py-1 border border-border rounded bg-white font-mono"
              >
                {allRuns.map((r, idx) => {
                    const best = recommendedModel(r);
                  return (
                    <option key={r.id} value={r.id}>
                      Run #{allRuns.length - idx}: {best?.algorithm || r.problemType} ({displayScore(modelMetric(best, runMetric(r)), 3)})
                    </option>
                  );
                })}
              </select>
            </>
          )}
          <label className="text-xs text-muted-foreground">Model:</label>
          <select
            value={activeModelId}
            onChange={e => setSelectedModelId(e.target.value)}
            className="text-xs px-2 py-1 border border-border rounded bg-white"
          >
            {trainedModels.map(m => (
              <option key={m.id} value={m.id}>{m.name}{m.isBest ? " (best)" : ""}</option>
            ))}
          </select>
          {explainability && (
            <button
              onClick={() => navigateStage("deploy")}
              className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90"
            >
              Continue to Deploy →
            </button>
          )}
        </div>
      </div>

      {loading && (
        <div className="text-xs text-muted-foreground flex items-center gap-2 py-8 justify-center">
          <Loader2 className="w-4 h-4 animate-spin" /> Computing explanations…
        </div>
      )}

      {!loading && explainError && !explainability && (
        <div className="border border-red-200 bg-red-50 text-red-700 rounded-md p-4 text-xs flex items-center justify-between">
          <span>Failed to compute explainability: {explainError}</span>
          <button
            type="button"
            onClick={() => {
              attemptedRef.current.delete(activeModelId);
              setExplainError(null);
              const m = (training.models || []).find(item => item.id === activeModelId);
              if (m) {
                setFetchingModelId(activeModelId);
                void runExplainability(m.id, m.modelKey, training.problemType)
                  .catch((e: any) => setExplainError(e?.message || "Retry failed"))
                  .finally(() => setFetchingModelId(prev => (prev === activeModelId ? null : prev)));
              }
            }}
            className="px-2.5 py-1 bg-primary text-primary-foreground rounded hover:bg-primary/90 shrink-0 ml-3"
          >
            Retry
          </button>
        </div>
      )}

      {!loading && explainability && (
        <ExplainabilityView explainability={explainability} problemType={training.problemType} />
      )}
    </div>
  );
}

export function ExplainabilityView({ explainability, problemType }: {
  explainability: ExplainabilityResult;
  problemType: ProblemType;
}) {
  const { rocCurve, prCurve } = explainability;
  const images = explainability.predictionExamples?.filter(example =>
    example.thumbnailDataUrl?.startsWith("data:image/png;base64,")
  ) ?? [];
  return (
    <div className="grid min-w-0 grid-cols-1 gap-3 xl:grid-cols-2 [&>div]:min-w-0 [&>div]:bg-card">
      {problemType === "classification" && (!rocCurve || !prCurve) && (
        <p className="rounded-md border bg-card px-4 py-3 text-xs text-muted-foreground xl:col-span-2">
          {(!rocCurve && !prCurve) ? "ROC and precision-recall curves are unavailable for this evaluation." :
            !rocCurve ? "ROC curve unavailable for this evaluation." : "Precision-recall curve unavailable for this evaluation."}
        </p>
      )}
      {/* Feature Importance */}
      {explainability.featureImportance && explainability.featureImportance.length > 0 && (
        <div className="border border-border rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Brain className="w-4 h-4 text-muted-foreground" />
            <h3 className="workspace-heading">Feature Importance</h3>
            <span className="text-[13px] text-muted-foreground ml-auto">Built-in model importance</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={explainability.featureImportance.slice(0, 15)} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" tick={{ fontSize: 10 }} />
              <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={140} />
              <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: any) => Number(v ?? 0).toFixed(4)} />
              <Bar isAnimationActive={false} dataKey="importance" fill="#1f2937" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* SHAP Mean |SHAP| Summary */}
      {explainability.shapSummary && explainability.shapSummary.length > 0 && (
        <div className="border border-border rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Brain className="w-4 h-4 text-emerald-600" />
            <h3 className="workspace-heading">SHAP Feature Impact (Mean |SHAP|)</h3>
            <span className="text-[13px] text-muted-foreground ml-auto">Held-out test set Shapley attributions</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={explainability.shapSummary.slice(0, 15)} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" tick={{ fontSize: 10 }} />
              <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={140} />
              <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: any) => Number(v).toFixed(4)} />
              <Bar isAnimationActive={false} dataKey="shap" fill="#059669" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Permutation Importance */}
      {explainability.permutationImportance && explainability.permutationImportance.length > 0 && (
        <div className="border border-border rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Zap className="w-4 h-4 text-muted-foreground" />
            <h3 className="workspace-heading">Permutation Importance</h3>
            <span className="text-[13px] text-muted-foreground ml-auto">Model-agnostic — measures actual impact on performance</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={explainability.permutationImportance.slice(0, 15)} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" tick={{ fontSize: 10 }} />
              <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={140} />
              <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: any) => Number(v ?? 0).toFixed(4)} />
              <Bar isAnimationActive={false} dataKey="importance" fill="#6b7280" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Confusion Matrix */}
      {explainability.confusionMatrix && (
        <div className="border border-border rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Activity className="w-4 h-4 text-muted-foreground" />
            <h3 className="workspace-heading">Confusion Matrix</h3>
          </div>
          <ConfusionMatrixView
            labels={explainability.confusionMatrix.labels}
            matrix={explainability.confusionMatrix.matrix}
          />
        </div>
      )}

      {/* ROC Curve */}
      {rocCurve && (
        <div className="border border-border rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <GitCompareArrows className="w-4 h-4 text-muted-foreground" />
            <h3 className="workspace-heading">ROC Curve</h3>
            <span className="ml-auto text-xs font-mono">AUC = {rocCurve.auc.toFixed(4)}</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={rocCurve.fpr.map((fpr: number, i: number) => ({ fpr, tpr: rocCurve.tpr[i] }))}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" dataKey="fpr" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: "False Positive Rate", position: "insideBottom", offset: -5, fontSize: 10 }} />
              <YAxis type="number" dataKey="tpr" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: "True Positive Rate", angle: -90, position: "insideLeft", fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#9ca3af" strokeDasharray="3 3" />
              <Line isAnimationActive={false} type="monotone" dataKey="tpr" stroke="#1f2937" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* PR Curve */}
      {prCurve && (
        <div className="border border-border rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <GitCompareArrows className="w-4 h-4 text-muted-foreground" />
            <h3 className="workspace-heading">Precision-Recall Curve</h3>
            <span className="ml-auto text-xs font-mono">AP = {prCurve.ap.toFixed(4)}</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={prCurve.recall.map((r: number, i: number) => ({ r, p: prCurve.precision[i] }))}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" dataKey="r" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: "Recall", position: "insideBottom", offset: -5, fontSize: 10 }} />
              <YAxis type="number" dataKey="p" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: "Precision", angle: -90, position: "insideLeft", fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <Line isAnimationActive={false} type="monotone" dataKey="p" stroke="#1f2937" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Residuals */}
      {explainability.residuals && (
        <div className="border border-border rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Activity className="w-4 h-4 text-muted-foreground" />
            <h3 className="text-sm font-medium">Residuals vs predicted values</h3>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" dataKey="predicted" name="Predicted" tick={{ fontSize: 10 }} label={{ value: "Predicted", position: "insideBottom", offset: -5, fontSize: 10 }} />
              <YAxis type="number" dataKey="residual" name="Actual − predicted" tick={{ fontSize: 10 }} label={{ value: "Residual", angle: -90, position: "insideLeft", fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="4 3" />
              <Scatter data={explainability.residuals.predicted.map((predicted, i) => ({
                predicted, residual: explainability.residuals?.residual[i],
              })).filter(point => finiteScore(point.predicted) !== undefined && finiteScore(point.residual) !== undefined)}
                fill="#2454c6" isAnimationActive={false} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      )}

      {images.length > 0 && (
        <section aria-label="Validation image predictions" className="bi-card p-4 xl:col-span-2">
          <h3 className="text-sm font-semibold">Validation image predictions</h3>
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-4">
            {images.map((example, index) => (
              <figure key={index} className="min-w-0 overflow-hidden rounded-md border">
                {/* eslint-disable-next-line @next/next/no-img-element -- The API supplies a local, authenticated thumbnail. */}
                <img alt={`Validation image ${index + 1}`} src={example.thumbnailDataUrl} loading="lazy" className="h-24 w-full bg-muted object-contain" />
                <figcaption className="space-y-1 break-words p-2 text-xs">
                  <p className="font-semibold">{String(example.prediction)}</p>
                  <p className="text-muted-foreground">Actual {String(example.actual ?? "—")}</p>
                  {finiteScore(example.confidence) !== undefined && <p className="text-muted-foreground">{(example.confidence! * 100).toFixed(1)}% confidence</p>}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>
      )}
      {images.length === 0 && explainability.predictionExamples && explainability.predictionExamples.length > 0 && (
        <div className="border border-border rounded-md overflow-hidden">
          <div className="bg-muted px-4 py-2 border-b border-border flex items-center gap-2">
            <Eye className="w-4 h-4 text-muted-foreground" />
            <span className="text-xs font-medium">Sample Predictions</span>
          </div>
          <div className="divide-y divide-border">
            {explainability.predictionExamples.map((ex: any, i: number) => (
              <div key={i} className="px-4 py-3">
                  <div className="mb-2 flex flex-wrap items-center gap-3">
                  <span className="text-[13px] font-mono text-muted-foreground">#{i + 1}</span>
                  <div className="flex items-center gap-2 text-xs">
                    <span className="text-muted-foreground">Prediction:</span>
                    <span className="font-mono font-medium px-2 py-0.5 bg-muted rounded">{String(ex.prediction)}</span>
                  </div>
                  {ex.actual !== undefined && ex.actual !== null && (
                    <div className="flex items-center gap-2 text-xs">
                      <span className="text-muted-foreground">Actual:</span>
                      <span className="font-mono px-2 py-0.5 bg-muted rounded">{String(ex.actual)}</span>
                    </div>
                  )}
                  {ex.confidence !== null && ex.confidence !== undefined && (
                    <div className="flex items-center gap-2 text-xs">
                      <span className="text-muted-foreground">Confidence:</span>
                      <span className="font-mono">{(ex.confidence * 100).toFixed(1)}%</span>
                    </div>
                  )}
                </div>
                <details>
                  <summary className="text-[13px] text-muted-foreground cursor-pointer hover:text-foreground">Input features</summary>
                  <div className="mt-1 grid grid-cols-2 md:grid-cols-4 gap-1 text-[13px] font-mono">
                    {Object.entries(ex.input || {}).slice(0, 8).map(([k, v]: any) => (
                      <span key={k} className="px-1.5 py-0.5 bg-muted rounded">
                        {k}: {typeof v === "number" ? v.toFixed(3) : String(v)}
                      </span>
                    ))}
                  </div>
                </details>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function ConfusionMatrixView({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  // Compute max via loop to avoid "Maximum call stack size exceeded" on large matrices
  let max = 0;
  for (const row of matrix) {
    for (const v of row) {
      if (v > max) max = v;
    }
  }
  // Avoid zero division
  if (max === 0) max = 1;
  return (
    <div tabIndex={0} role="region" aria-label="Confusion matrix values" className="overflow-auto">
      <table className="text-xs">
        <caption className="sr-only">Confusion matrix. Rows are actual classes. Columns are predicted classes.</caption>
        <thead>
          <tr>
            <th className="p-2"></th>
            <th colSpan={labels.length} className="p-2 text-center text-[13px] text-muted-foreground uppercase">Predicted</th>
          </tr>
          <tr>
            <th scope="col" className="p-2">Actual</th>
            {labels.map(l => (
              <th scope="col" key={l} className="p-2 font-medium">{l}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={i}>
              <th scope="row" className="p-2 font-medium">{labels[i]}</th>
              {row.map((v, j) => {
                const isDiagonal = i === j;
                const intensity = v / max;
                return (
                  <td
                    key={j}
                    className="p-3 text-center font-mono"
                    style={{
                      backgroundColor: isDiagonal
                        ? `rgba(16, 185, 129, ${intensity * 0.7 + 0.1})`
                        : `rgba(220, 38, 38, ${intensity * 0.7 + 0.05})`,
                      color: "#172033",
                    }}
                  >
                    {v}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
