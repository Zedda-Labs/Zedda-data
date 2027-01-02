"use client";

import { useMemo, useRef, useState } from "react";
import type { ModelResult, TrainingRun } from "@/lib/types";
import { displayScore, durationLabel, evaluationScores, finiteScore, measuredScore, metricLabel, recommendedModel, runDuration, runMetric, scoreContext } from "@/lib/model-evaluation";
import {
  GitCompareArrows,
  Loader2,
  ShieldCheck,
  Activity,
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
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { cn } from "@/lib/utils";

const OVERLAY_COLORS = ["#4f46e5", "#059669", "#f59e0b", "#dc2626"];

function comparableKey(run: TrainingRun) {
  return JSON.stringify([run.datasetVersionId, run.targetColumn, run.problemType, run.testSize, runMetric(run)]);
}

function generalizationGap(run: TrainingRun, model?: ModelResult) {
  const scores = evaluationScores(run, model);
  if (runMetric(run) === "mAP_50" || scores.train == null || scores.primary == null) return undefined;
  return scores.train - scores.primary;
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
  const [registrationError, setRegistrationError] = useState("");
  const opener = useRef<HTMLElement | null>(null);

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
  const comparable = compared.length >= 2 && Boolean(compared[0].datasetVersionId) &&
    compared.every(run => comparableKey(run) === comparableKey(compared[0]));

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
    if (!comparable) return null;
    const candidates = compared
      .map(run => {
        const best = recommendedModel(run);
        const score = evaluationScores(run, best).primary;
        if (!best || score == null) return null;
        return { run, best, score };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    if (candidates.length < 2) return null;
    candidates.sort((a, b) => b.score - a.score || Number(a.best.isOverfit) - Number(b.best.isOverfit));
    const winner = candidates[0];
    const runnerUp = candidates[1];
    const scoreDelta = winner.score - runnerUp.score;

    return {
      winner,
      runnerUp,
      scoreDelta,
      runNumber: runIndexMap[winner.run.id] || 1,
    };
  }, [compared, comparable, runIndexMap]);

  const barChartData = useMemo(() => {
    return compared.map(run => {
      const scores = evaluationScores(run, recommendedModel(run));
      return {
        label: `Run #${runIndexMap[run.id] || "?"}`,
        testScore: scores.primary ?? null,
        cvScore: scores.cv ?? null,
        trainScore: runMetric(run) === "mAP_50" ? null : scores.train ?? null,
      };
    });
  }, [compared, runIndexMap]);

  // Overlay DL validation curves when >=1 compared runs include PyTorch/DL epoch history
  const dlCurveData = useMemo(() => {
    const dlEntries = compared
      .map((run, idx) => {
        const dlModel = run.models.find(m => Array.isArray(m.trainingHistory) && m.trainingHistory.length > 0);
        if (!dlModel?.trainingHistory?.some(point => finiteScore(point.val_loss) !== undefined)) return null;
        return {
          key: `run_${runIndexMap[run.id] || idx + 1}`,
          label: `Run #${runIndexMap[run.id] || idx + 1} (${dlModel.name})`,
          history: dlModel.trainingHistory,
          color: OVERLAY_COLORS[idx % OVERLAY_COLORS.length],
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    if (dlEntries.length === 0) return { series: dlEntries, rows: [] as Record<string, number>[] };

    const epochs = new Map<number, Record<string, number>>();
    for (const series of dlEntries) {
      for (const point of series.history) {
        const loss = finiteScore(point.val_loss);
        if (loss === undefined) continue;
        const row = epochs.get(point.epoch) ?? { epoch: point.epoch };
        row[series.key] = loss;
        epochs.set(point.epoch, row);
      }
    }
    return { series: dlEntries, rows: [...epochs.values()].sort((a, b) => a.epoch - b.epoch) };
  }, [compared, runIndexMap]);

  const diffRows = useMemo(() => {
    const extractors: Array<{ label: string; get: (r: TrainingRun) => string }> = [
      { label: "Target Column", get: r => r.targetColumn || "(unsupervised)" },
      { label: "Problem Type", get: r => r.problemType },
      { label: "Best algorithm", get: r => recommendedModel(r)?.algorithm || "—" },
      { label: "Evaluation metric", get: r => `${metricLabel(runMetric(r))} · ${scoreContext(r)}` },
      { label: "Evaluation score", get: r => displayScore(evaluationScores(r, recommendedModel(r)).primary) },
      { label: "Train score", get: r => displayScore(evaluationScores(r, recommendedModel(r)).train) },
      { label: "CV and spread", get: r => { const s = evaluationScores(r, recommendedModel(r)); return s.cv == null ? "—" : `${displayScore(s.cv)}${s.cvStd == null ? "" : ` ± ${displayScore(s.cvStd)}`}`; } },
      { label: "Train − evaluation", get: r => displayScore(generalizationGap(r, recommendedModel(r))) },
      { label: "Test Split / CV Folds", get: r => `${Math.round(r.testSize * 100)}% / ${r.cvFolds}x` },
      { label: "Optuna HPO", get: r => (r.params?.enable_optuna || recommendedModel(r)?.optunaParams ? "enabled" : "off") },
      { label: "Duration", get: r => `${durationLabel(runDuration(r))}${r.cacheHit ? " (cached)" : ""}` },
      { label: "Best model fit time", get: r => durationLabel(measuredScore(recommendedModel(r), "fitTimeMs")) },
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
    setRegistrationError("");
    try {
      await onRegisterWinner(
        verdict.winner.best.id,
        `Promoted from Run #${verdict.runNumber} comparison auto-verdict`
      );
    } catch (error) {
      setRegistrationError(error instanceof Error ? error.message : "Could not register this model.");
    } finally {
      setRegistering(false);
    }
  };

  return (
    <Dialog open onOpenChange={open => { if (!open) onClose(); }}>
      <DialogContent showCloseButton={false}
        onOpenAutoFocus={() => { opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null; }}
        onCloseAutoFocus={event => { if (opener.current?.isConnected) { event.preventDefault(); opener.current.focus(); } }}
        className="inset-y-0 right-0 left-auto flex h-dvh w-full max-w-full translate-x-0 translate-y-0 flex-col gap-0 overflow-hidden rounded-none bg-card p-0 motion-reduce:animate-none sm:max-w-4xl">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-border flex items-center justify-between bg-muted">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-accent text-primary flex items-center justify-center">
              <GitCompareArrows className="w-4 h-4" />
            </div>
            <div>
              <DialogTitle className="text-sm">Compare training runs</DialogTitle>
              <DialogDescription className="mt-1 text-xs">
                Review evaluation scores, fit time and configuration across 2–4 runs.
              </DialogDescription>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded hover:bg-muted text-muted-foreground hover:text-foreground"
            title="Close comparison"
            aria-label="Close comparison"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {/* Run Selector Strip */}
          <div className="space-y-1.5">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
              Select Runs to Compare ({compared.length}/4 active)
            </p>
            <div className="flex flex-wrap gap-2">
              {runs.map((r) => {
                const active = selectedIds.includes(r.id);
                const best = recommendedModel(r);
                return (
                  <button
                    key={r.id}
                    onClick={() => toggleRun(r.id)}
                    aria-pressed={active}
                    className={cn(
                      "px-2.5 py-1.5 rounded-md border text-xs flex items-center gap-1.5 transition",
                      active
                        ? "border-primary/40 bg-accent text-primary font-medium"
                        : "border-border bg-white text-muted-foreground hover:bg-muted"
                    )}
                  >
                    <span className="font-mono text-[10px] font-bold">
                      #{runIndexMap[r.id]}
                    </span>
                    <span>{best?.algorithm || r.problemType}</span>
                    <span className="font-mono text-[10px] text-muted-foreground">
                      ({displayScore(evaluationScores(r, best).primary, 3)})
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
                    {verdict.scoreDelta === 0 ? "Highest score tied" : `Run #${verdict.runNumber} leads on ${metricLabel(runMetric(verdict.winner.run))}`}
                  </span>
                  {verdict.winner.best.isOverfit && (
                    <Badge variant="outline" className="text-[9px] bg-amber-50 border-amber-300 text-amber-700">
                      Overfit flag
                    </Badge>
                  )}
                </div>
                <p className="text-xs text-emerald-900">
                  {verdict.winner.best.name} · {scoreContext(verdict.winner.run)} {displayScore(verdict.winner.score)}
                  {verdict.scoreDelta > 0 && ` (+${displayScore(verdict.scoreDelta)} vs Run #${runIndexMap[verdict.runnerUp.run.id]})`}
                </p>
              </div>

              {onRegisterWinner && verdict.scoreDelta > 0 && (
                <button
                  onClick={() => void handleRegisterWinner()}
                  disabled={registering}
                  className="text-xs px-3 py-1.5 rounded bg-emerald-700 hover:bg-emerald-800 text-white flex items-center gap-1.5 shrink-0 disabled:opacity-50"
                >
                  {registering ? <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" /> : <ShieldCheck className="w-3.5 h-3.5" />}
                  Register Winner to Staging
                </button>
              )}
            </div>
          )}
          {registrationError && <p role="alert" className="text-sm text-destructive">{registrationError}</p>}

          {/* Metric Overlay Chart */}
          {comparable && barChartData.some(row => row.testScore !== null) ? <div className="bi-card p-4 space-y-2">
            <h4 className="text-xs font-semibold text-foreground">
              {metricLabel(runMetric(compared[0]))} across runs
            </h4>
            <ResponsiveContainer width="100%" height={230}>
              <BarChart data={barChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                <YAxis domain={[(min: number) => Math.min(0, min), 1]} tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {barChartData.some(row => row.trainScore !== null) && <Bar dataKey="trainScore" name="Train" fill="#8295b3" isAnimationActive={false} />}
                {barChartData.some(row => row.cvScore !== null) && <Bar dataKey="cvScore" name="CV" fill="#0e827b" isAnimationActive={false} />}
                <Bar dataKey="testScore" name={scoreContext(compared[0])} fill="var(--primary)" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div> : <p className="bi-card p-4 text-sm text-muted-foreground">
            {comparable ? "Comparable evaluation scores are unavailable." : "A shared ranking requires the same dataset version, target, split and metric. Individual results are shown below."}
          </p>}

          {/* DL Epoch Curve Overlay if present */}
          {dlCurveData.series.length > 0 && (
            <div className="bi-card p-4 space-y-2">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-semibold text-foreground flex items-center gap-1.5">
                  <Activity className="w-3.5 h-3.5 text-primary" />
                  Neural Network / CNN Epoch Overlay
                </h4>
                <span className="text-[10px] font-mono text-muted-foreground">Validation loss</span>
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
                      isAnimationActive={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

          {/* Parameter & Telemetry Diff Table */}
          <div className="bi-card overflow-hidden">
            <div className="px-4 py-2.5 bg-muted border-b border-border flex items-center justify-between">
              <span className="text-xs font-semibold text-foreground">Config, Telemetry & Env Diff Matrix</span>
              <span className="text-[10px] text-amber-700 bg-amber-50 border border-amber-200 px-2 py-0.5 rounded font-mono">
                Amber = changed across runs
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-border text-left text-muted-foreground">
                    <th className="px-3 py-2 font-medium w-48">Dimension</th>
                    {compared.map(r => (
                      <th key={r.id} className="px-3 py-2 font-mono text-[11px] font-semibold text-foreground">
                        Run #{runIndexMap[r.id]}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {diffRows.map(row => (
                    <tr key={row.label} className={row.changed ? "bg-amber-50/40" : ""}>
                      <td className="px-3 py-2 font-medium text-muted-foreground">{row.label}</td>
                      {row.vals.map((val, i) => (
                        <td
                          key={`${row.label}-${i}`}
                          className={cn(
                            "px-3 py-2 font-mono text-[11px]",
                            row.changed ? "text-foreground font-semibold" : "text-muted-foreground"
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
      </DialogContent>
    </Dialog>
  );
}
