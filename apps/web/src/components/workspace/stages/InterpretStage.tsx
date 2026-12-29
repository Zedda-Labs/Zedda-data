"use client";

import { useState, useEffect, useRef } from "react";
import { useAutoSage } from "@/lib/store";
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
    return <div className="text-sm text-stone-500">Train a model first.</div>;
  }

  const explainability = project.explainability?.[activeModelId];
  const loading = fetchingModelId === activeModelId && !explainability;

  return (
    <div className="space-y-6 max-w-6xl">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-lg font-semibold">Model Interpretation</h2>
          <p className="text-sm text-stone-500 mt-0.5">Understand why your model makes the predictions it does across any experiment run.</p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          {allRuns.length > 1 && (
            <>
              <label className="text-xs text-stone-500">Run:</label>
              <select
                value={training.id}
                onChange={e => {
                  selectActiveTrainingRun(e.target.value);
                  setSelectedModelId("");
                }}
                className="text-xs px-2 py-1 border border-stone-300 rounded bg-white font-mono"
              >
                {allRuns.map((r, idx) => {
                  const best = r.models.find(m => m.isBest) || r.models[0];
                  return (
                    <option key={r.id} value={r.id}>
                      Run #{allRuns.length - idx}: {best?.algorithm || r.problemType} ({(best?.testScore ?? 0).toFixed(3)})
                    </option>
                  );
                })}
              </select>
            </>
          )}
          <label className="text-xs text-stone-500">Model:</label>
          <select
            value={activeModelId}
            onChange={e => setSelectedModelId(e.target.value)}
            className="text-xs px-2 py-1 border border-stone-300 rounded bg-white"
          >
            {trainedModels.map(m => (
              <option key={m.id} value={m.id}>{m.name}{m.isBest ? " (best)" : ""}</option>
            ))}
          </select>
          {explainability && (
            <button
              onClick={() => navigateStage("deploy")}
              className="text-xs px-3 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800"
            >
              Continue to Deploy →
            </button>
          )}
        </div>
      </div>

      {loading && (
        <div className="text-xs text-stone-400 flex items-center gap-2 py-8 justify-center">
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
            className="px-2.5 py-1 bg-stone-900 text-white rounded hover:bg-stone-800 shrink-0 ml-3"
          >
            Retry
          </button>
        </div>
      )}

      {!loading && explainability && (
        <ExplainabilityView explainability={explainability} />
      )}
    </div>
  );
}

function ExplainabilityView({ explainability }: any) {
  return (
    <div className="space-y-4">
      {/* Feature Importance */}
      {explainability.featureImportance && explainability.featureImportance.length > 0 && (
        <div className="border border-stone-200 rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Brain className="w-4 h-4 text-stone-500" />
            <h3 className="text-xs font-medium">Feature Importance</h3>
            <span className="text-[10px] text-stone-400 ml-auto">Built-in model importance</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={explainability.featureImportance.slice(0, 15)} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" tick={{ fontSize: 10 }} />
              <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={140} />
              <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: any) => v.toFixed(4)} />
              <Bar dataKey="importance" fill="#1f2937" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* SHAP Mean |SHAP| Summary */}
      {explainability.shapSummary && explainability.shapSummary.length > 0 && (
        <div className="border border-stone-200 rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Brain className="w-4 h-4 text-emerald-600" />
            <h3 className="text-xs font-medium">SHAP Feature Impact (Mean |SHAP|)</h3>
            <span className="text-[10px] text-stone-400 ml-auto">Held-out test set Shapley attributions</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={explainability.shapSummary.slice(0, 15)} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" tick={{ fontSize: 10 }} />
              <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={140} />
              <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: any) => Number(v).toFixed(4)} />
              <Bar dataKey="shap" fill="#059669" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Permutation Importance */}
      {explainability.permutationImportance && explainability.permutationImportance.length > 0 && (
        <div className="border border-stone-200 rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Zap className="w-4 h-4 text-stone-500" />
            <h3 className="text-xs font-medium">Permutation Importance</h3>
            <span className="text-[10px] text-stone-400 ml-auto">Model-agnostic — measures actual impact on performance</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={explainability.permutationImportance.slice(0, 15)} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" tick={{ fontSize: 10 }} />
              <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={140} />
              <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: any) => v.toFixed(4)} />
              <Bar dataKey="importance" fill="#6b7280" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Confusion Matrix */}
      {explainability.confusionMatrix && (
        <div className="border border-stone-200 rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Activity className="w-4 h-4 text-stone-500" />
            <h3 className="text-xs font-medium">Confusion Matrix</h3>
          </div>
          <ConfusionMatrixView
            labels={explainability.confusionMatrix.labels}
            matrix={explainability.confusionMatrix.matrix}
          />
        </div>
      )}

      {/* ROC Curve */}
      {explainability.rocCurve && (
        <div className="border border-stone-200 rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <GitCompareArrows className="w-4 h-4 text-stone-500" />
            <h3 className="text-xs font-medium">ROC Curve</h3>
            <span className="ml-auto text-xs font-mono">AUC = {explainability.rocCurve.auc.toFixed(4)}</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={explainability.rocCurve.fpr.map((fpr: number, i: number) => ({ fpr, tpr: explainability.rocCurve.tpr[i] }))}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" dataKey="fpr" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: "False Positive Rate", position: "insideBottom", offset: -5, fontSize: 10 }} />
              <YAxis type="number" dataKey="tpr" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: "True Positive Rate", angle: -90, position: "insideLeft", fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#9ca3af" strokeDasharray="3 3" />
              <Line type="monotone" dataKey="tpr" stroke="#1f2937" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* PR Curve */}
      {explainability.prCurve && (
        <div className="border border-stone-200 rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <GitCompareArrows className="w-4 h-4 text-stone-500" />
            <h3 className="text-xs font-medium">Precision-Recall Curve</h3>
            <span className="ml-auto text-xs font-mono">AP = {explainability.prCurve.ap.toFixed(4)}</span>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={explainability.prCurve.recall.map((r: number, i: number) => ({ r, p: explainability.prCurve.precision[i] }))}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" dataKey="r" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: "Recall", position: "insideBottom", offset: -5, fontSize: 10 }} />
              <YAxis type="number" dataKey="p" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: "Precision", angle: -90, position: "insideLeft", fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="p" stroke="#1f2937" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Residuals */}
      {explainability.residuals && (
        <div className="border border-stone-200 rounded-md p-4">
          <div className="flex items-center gap-2 mb-3">
            <Activity className="w-4 h-4 text-stone-500" />
            <h3 className="text-xs font-medium">Residual Plot (Predicted vs Actual)</h3>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis type="number" dataKey="predicted" name="Predicted" tick={{ fontSize: 10 }} label={{ value: "Predicted", position: "insideBottom", offset: -5, fontSize: 10 }} />
              <YAxis type="number" dataKey="actual" name="Actual" tick={{ fontSize: 10 }} label={{ value: "Actual", angle: -90, position: "insideLeft", fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <Scatter data={explainability.residuals.predicted.map((p: number, i: number) => ({ predicted: p, actual: explainability.residuals.actual[i] }))} fill="#1f2937" />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Prediction Examples */}
      {explainability.predictionExamples && explainability.predictionExamples.length > 0 && (
        <div className="border border-stone-200 rounded-md overflow-hidden">
          <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
            <Eye className="w-4 h-4 text-stone-500" />
            <span className="text-xs font-medium">Sample Predictions</span>
          </div>
          <div className="divide-y divide-stone-100">
            {explainability.predictionExamples.map((ex: any, i: number) => (
              <div key={i} className="px-4 py-3">
                <div className="flex items-center gap-3 mb-2">
                  <span className="text-[10px] font-mono text-stone-400">#{i + 1}</span>
                  <div className="flex items-center gap-2 text-xs">
                    <span className="text-stone-500">Prediction:</span>
                    <span className="font-mono font-medium px-2 py-0.5 bg-stone-100 rounded">{String(ex.prediction)}</span>
                  </div>
                  {ex.actual !== undefined && ex.actual !== null && (
                    <div className="flex items-center gap-2 text-xs">
                      <span className="text-stone-500">Actual:</span>
                      <span className="font-mono px-2 py-0.5 bg-stone-100 rounded">{String(ex.actual)}</span>
                    </div>
                  )}
                  {ex.confidence !== null && ex.confidence !== undefined && (
                    <div className="flex items-center gap-2 text-xs">
                      <span className="text-stone-500">Confidence:</span>
                      <span className="font-mono">{(ex.confidence * 100).toFixed(1)}%</span>
                    </div>
                  )}
                </div>
                <details>
                  <summary className="text-[10px] text-stone-500 cursor-pointer hover:text-stone-700">Input features</summary>
                  <div className="mt-1 grid grid-cols-2 md:grid-cols-4 gap-1 text-[10px] font-mono">
                    {Object.entries(ex.input).slice(0, 8).map(([k, v]: any) => (
                      <span key={k} className="px-1.5 py-0.5 bg-stone-50 rounded">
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
    <div className="overflow-auto">
      <table className="text-xs">
        <thead>
          <tr>
            <th className="p-2"></th>
            <th colSpan={labels.length} className="p-2 text-center text-[10px] text-stone-500 uppercase">Predicted</th>
          </tr>
          <tr>
            <th className="p-2"></th>
            {labels.map(l => (
              <th key={l} className="p-2 font-mono">{l}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr>
            <th className="p-2 text-[10px] text-stone-500 uppercase rotate-180" style={{ writingMode: "vertical-rl" }}>Actual</th>
            <td></td>
          </tr>
          {matrix.map((row, i) => (
            <tr key={i}>
              <th className="p-2 font-mono">{labels[i]}</th>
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
                      color: intensity > 0.5 ? "white" : "#374151",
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
