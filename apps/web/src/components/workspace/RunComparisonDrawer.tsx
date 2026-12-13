"use client";

import { useMemo, useState } from "react";
import type { ModelResult, TrainingRun } from "@/lib/types";
import {
  CheckCircle2,
  GitCompareArrows,
  Loader2,
  ShieldCheck,
  Sparkles,
  Trophy,
  X,
  Zap,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  LineChart,
  Line,
} from "recharts";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

const OVERLAY_COLORS = ["#4f46e5", "#059669", "#f59e0b", "#dc2626"];

function getPrimaryMetricKey(problemType: string): string {
  if (problemType === "regression") return "r2";
  if (problemType === "clustering") return "silhouette";
  return "accuracy";
}

function getBestModel(run: TrainingRun): ModelResult | undefined {
  const trained = run.models.filter(m => m.status === "trained");
  return trained.find(m => m.isBest) || trained[0] || run.models[0];
}

function computeGeneralizationGap(m?: ModelResult): number {
  if (!m) return 0;
  return Math.max(0, (m.trainScore || 0) - (m.testScore || 0));
}

export function RunComparisonDrawer({
  runs,
  initialSelectedIds,
  onClose,
  onRegisterWinner,
}: {
  runs: TrainingRun[];
  initialSelectedIds?: string[];
  onClose: () => void;
  onRegisterWinner?: (modelArtifactId: string, note: string) => Promise<void>;
}) {
  const [selectedIds, setSelectedIds] = useState<string[]>(() => {
    if (initialSelectedIds && initialSelectedIds.length >= 2) return initialSelectedIds.slice(0, 4);
    return runs.slice(0, Math.min(3, runs.length)).map(r => r.id);
  });
  const [registering, setRegistering] = useState(false);

  const runIndexMap = useMemo(() => {
    const map: Record<string, number> = {};
    // Oldest = Run #1, newest = Run #N
    const chronological = [...runs].reverse();
    chronological.forEach((r, idx) => {
      map[r.id] = idx + 1;
    });
    return map;
  }, [runs]);

  const compared = useMemo(
    () => runs.filter(r => selectedIds.includes(r.id)).slice(0, 4),
    [runs, selectedIds]
  );

  const toggleRun = (runId: string) => {
    setSelectedIds(prev => {
      if (prev.includes(runId)) {
        if (prev.length <= 2) return prev;
        return prev.filter(id => id !== runId);
      }
      if (prev.length >= 4) return [...prev.slice(1), runId];
      return [...prev, runId];
    });
  };

  const verdict = useMemo(() => {
    if (compared.length < 2) return null;
    const candidates = compared
      .map(run => {
        const best = getBestModel(run);
        if (!best) return null;
        const gap = computeGeneralizationGap(best);
        const overfitPenalty = best.isOverfit ? 0.05 : 0;
        const compositeScore = (best.testScore || 0) - gap * 0.2 - overfitPenalty;
        return { run, best, gap, compositeScore };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    if (candidates.length === 0) return null;
    candidates.sort((a, b) => b.compositeScore - a.compositeScore);
    const winner = candidates[0];
    const runnerUp = candidates[1];
    const scoreDelta = runnerUp ? winner.best.testScore - runnerUp.best.testScore : 0;
    const gapDelta = runnerUp ? runnerUp.gap - winner.gap : 0;

    return {
      winner,
      runnerUp,
      scoreDelta,
      gapDelta,
      runNumber: runIndexMap[winner.run.id] || 1,
    };
  }, [compared, runIndexMap]);

  const barChartData = useMemo(() => {
    return compared.map(run => {
      const best = getBestModel(run);
      const metricKey = getPrimaryMetricKey(run.problemType);
      const testVal = best?.metrics?.[metricKey] ?? best?.testScore ?? 0;
      return {
        label: `Run #${runIndexMap[run.id] || "?"} (${best?.algorithm || "—"})`,
        testScore: Number((testVal || 0).toFixed(4)),
        cvScore: Number((best?.cvScore || 0).toFixed(4)),
        trainScore: Number((best?.trainScore || 0).toFixed(4)),
      };
    });
  }, [compared, runIndexMap]);

  // Overlay DL validation curves when >=1 compared runs include PyTorch/DL epoch history
  const dlCurveData = useMemo(() => {
    const dlEntries = compared
      .map((run, idx) => {
        const dlModel = run.models.find(m => Array.isArray(m.trainingHistory) && m.trainingHistory.length > 0);
        if (!dlModel?.trainingHistory) return null;
        return {
          key: `run_${runIndexMap[run.id] || idx + 1}`,
          label: `Run #${runIndexMap[run.id] || idx + 1} (${dlModel.name})`,
          history: dlModel.trainingHistory,
          color: OVERLAY_COLORS[idx % OVERLAY_COLORS.length],
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    if (dlEntries.length === 0) return { series: dlEntries, rows: [] as Record<string, number>[] };

    const maxEpochs = Math.max(...dlEntries.map(s => s.history.length));
    const rows: Record<string, number>[] = [];
    for (let i = 0; i < maxEpochs; i++) {
      const row: Record<string, number> = { epoch: i + 1 };
      for (const s of dlEntries) {
        const pt = s.history[i];
        if (pt) {
          row[s.key] = Number((pt.val_metric ?? pt.val_loss ?? pt.train_loss).toFixed(4));
        }
      }
      rows.push(row);
    }
    return { series: dlEntries, rows };
  }, [compared, runIndexMap]);

  const diffRows = useMemo(() => {
    const extractors: Array<{ label: string; get: (r: TrainingRun) => string }> = [
      { label: "Target Column", get: r => r.targetColumn || "(unsupervised)" },
      { label: "Problem Type", get: r => r.problemType },
      { label: "Best Algorithm", get: r => getBestModel(r)?.algorithm || "—" },
      { label: "Test / Primary Score", get: r => (getBestModel(r)?.testScore ?? 0).toFixed(4) },
      { label: "CV Mean ± Std", get: r => { const m = getBestModel(r); return m ? `${m.cvScore.toFixed(4)} ± ${m.cvStd.toFixed(4)}` : "—"; } },
      { label: "Overfit Gap (Train - Test)", get: r => computeGeneralizationGap(getBestModel(r)).toFixed(4) },
      { label: "Test Split / CV Folds", get: r => `${Math.round(r.testSize * 100)}% / ${r.cvFolds}x` },
      { label: "Optuna HPO", get: r => (r.params?.enable_optuna || getBestModel(r)?.optunaParams ? "enabled" : "off") },
      { label: "Duration", get: r => r.cacheHit ? "0ms (cache hit)" : `${Math.round(r.durationMs || Math.max(0, r.completedAt - r.startedAt))}ms` },
      { label: "MLflow Run ID", get: r => r.mlflowRunId ? r.mlflowRunId.slice(0, 12) + "…" : "—" },
      { label: "Python / Sklearn Env", get: r => {
        const py = r.envSnapshot?.python ? String(r.envSnapshot.python) : "";
        const sk = r.envSnapshot?.scikit_learn ? String(r.envSnapshot.scikit_learn) : "";
        return py || sk ? `${py}${sk ? ` • sk ${sk}` : ""}` : "—";
      } },
    ];

    return extractors.map(row => {
      const vals = compared.map(row.get);
      const changed = new Set(vals).size > 1;
      return { label: row.label, vals, changed };
    });
  }, [compared]);

  const handleRegisterWinner = async () => {
    if (!verdict || !onRegisterWinner) return;
    setRegistering(true);
    try {
      await onRegisterWinner(
        verdict.winner.best.id,
        `Promoted from Run #${verdict.runNumber} comparison auto-verdict`
      );
    } finally {
      setRegistering(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/40 backdrop-blur-[1px] flex justify-end">
      <div className="w-full max-w-4xl bg-white h-full shadow-2xl border-l border-stone-200 flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-stone-200 flex items-center justify-between bg-stone-50">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-indigo-100 text-indigo-700 flex items-center justify-center">
              <GitCompareArrows className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-stone-900">
                Experiment Run Comparison & Auto-Verdict
              </h3>
              <p className="text-[11px] text-stone-500">
                Compare hyperparameters, generalization gap, Optuna params & latency across 2–4 runs
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded hover:bg-stone-200 text-stone-500"
            title="Close comparison"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {/* Run Selector Strip */}
          <div className="space-y-1.5">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-stone-500">
              Select Runs to Compare ({compared.length}/4 active)
            </p>
            <div className="flex flex-wrap gap-2">
              {runs.map((r) => {
                const active = selectedIds.includes(r.id);
                const best = getBestModel(r);
                return (
                  <button
                    key={r.id}
                    onClick={() => toggleRun(r.id)}
                    className={cn(
                      "px-2.5 py-1.5 rounded-md border text-xs flex items-center gap-1.5 transition",
                      active
                        ? "border-indigo-600 bg-indigo-50 text-indigo-900 font-medium"
                        : "border-stone-200 bg-white text-stone-600 hover:bg-stone-50"
                    )}
                  >
                    <span className="font-mono text-[10px] font-bold">
                      #{runIndexMap[r.id]}
                    </span>
                    <span>{best?.algorithm || r.problemType}</span>
                    <span className="font-mono text-[10px] text-stone-500">
                      ({(best?.testScore ?? 0).toFixed(3)})
                    </span>
                    {r.cacheHit && <Zap className="w-3 h-3 text-amber-500" />}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Deterministic Auto-Verdict Card */}
          {verdict && (
            <div className="border border-emerald-200 bg-emerald-50/70 rounded-lg p-4 flex flex-col md:flex-row md:items-center justify-between gap-3">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <Trophy className="w-4 h-4 text-amber-500" />
                  <span className="text-xs font-semibold text-emerald-950">
                    Auto-Verdict: Run #{verdict.runNumber} ({verdict.winner.best.name}) leads comparison
                  </span>
                  {!verdict.winner.best.isOverfit ? (
                    <Badge variant="outline" className="text-[9px] bg-white border-emerald-300 text-emerald-700">
                      <CheckCircle2 className="w-2.5 h-2.5 mr-1" /> Well-fit
                    </Badge>
                  ) : (
                    <Badge variant="outline" className="text-[9px] bg-amber-50 border-amber-300 text-amber-700">
                      Monitor overfit gap ({verdict.winner.gap.toFixed(3)})
                    </Badge>
                  )}
                </div>
                <p className="text-xs text-emerald-900">
                  Test score <span className="font-mono font-semibold">{verdict.winner.best.testScore.toFixed(4)}</span>
                  {verdict.runnerUp && (
                    <>
                      {" "}({verdict.scoreDelta >= 0 ? "+" : ""}{verdict.scoreDelta.toFixed(4)} vs Run #{runIndexMap[verdict.runnerUp.run.id]})
                      {verdict.gapDelta > 0.005 ? ` with ${(verdict.gapDelta).toFixed(3)} lower generalization gap` : ""}
                    </>
                  )}
                  .
                </p>
              </div>

              {onRegisterWinner && (
                <button
                  onClick={() => void handleRegisterWinner()}
                  disabled={registering}
                  className="text-xs px-3 py-1.5 rounded bg-emerald-700 hover:bg-emerald-800 text-white flex items-center gap-1.5 shrink-0 disabled:opacity-50"
                >
                  {registering ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <ShieldCheck className="w-3.5 h-3.5" />}
                  Register Winner to Staging
                </button>
              )}
            </div>
          )}

          {/* Metric Overlay Chart */}
          <div className="bi-card p-4 space-y-2">
            <h4 className="text-xs font-semibold text-stone-800">
              Train vs CV vs Held-Out Test Score Comparison
            </h4>
            <ResponsiveContainer width="100%" height={230}>
              <BarChart data={barChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="trainScore" name="Train" fill="#cbd5e1" radius={[3, 3, 0, 0]} />
                <Bar dataKey="cvScore" name="CV Mean" fill="#6366f1" radius={[3, 3, 0, 0]} />
                <Bar dataKey="testScore" name="Test" fill="#059669" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* DL Epoch Curve Overlay if present */}
          {dlCurveData.series.length > 0 && (
            <div className="bi-card p-4 space-y-2">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold text-stone-800 flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-indigo-600" />
                  Neural Network / CNN Epoch Overlay
                </h4>
                <span className="text-[10px] font-mono text-stone-400">Val metric / loss by epoch</span>
              </div>
              <ResponsiveContainer width="100%" height={210}>
                <LineChart data={dlCurveData.rows}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ fontSize: 11 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {dlCurveData.series.map(s => (
                    <Line
                      key={s.key}
                      type="monotone"
                      dataKey={s.key}
                      name={s.label}
                      stroke={s.color}
                      strokeWidth={2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

          {/* Parameter & Telemetry Diff Table */}
          <div className="bi-card overflow-hidden">
            <div className="px-4 py-2.5 bg-stone-50 border-b border-stone-200 flex items-center justify-between">
              <span className="text-xs font-semibold text-stone-800">Config, Telemetry & Env Diff Matrix</span>
              <span className="text-[10px] text-amber-700 bg-amber-50 border border-amber-200 px-2 py-0.5 rounded font-mono">
                Amber = changed across runs
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-stone-200 text-left text-stone-500">
                    <th className="px-3 py-2 font-medium w-48">Dimension</th>
                    {compared.map(r => (
                      <th key={r.id} className="px-3 py-2 font-mono text-[11px] font-semibold text-stone-800">
                        Run #{runIndexMap[r.id]}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-100">
                  {diffRows.map(row => (
                    <tr key={row.label} className={row.changed ? "bg-amber-50/40" : ""}>
                      <td className="px-3 py-2 font-medium text-stone-600">{row.label}</td>
                      {row.vals.map((val, i) => (
                        <td
                          key={`${row.label}-${i}`}
                          className={cn(
                            "px-3 py-2 font-mono text-[11px]",
                            row.changed ? "text-stone-900 font-semibold" : "text-stone-500"
                          )}
                        >
                          {val}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
