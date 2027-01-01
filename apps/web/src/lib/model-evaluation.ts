import type { ModelResult, TrainingRun } from "./types";

const METRIC_LABELS: Record<string, string> = {
  accuracy: "Accuracy", r2: "R²", silhouette: "Silhouette", mAP_50: "mAP@50",
  precision: "Precision", recall: "Recall", f1: "F1", roc_auc: "ROC AUC", pr_auc: "Average precision",
  rmse: "RMSE", mae: "MAE", meanIoU: "Mean IoU", inertia: "Inertia",
};
type ScoreKey = "trainScore" | "testScore" | "cvScore" | "cvStd" | "fitTimeMs";

export function finiteScore(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function metricLabel(key: string) {
  return METRIC_LABELS[key] ?? key.replaceAll("_", " ");
}

export function runMetric(run: TrainingRun) {
  if (run.problemType === "vision" && run.models.some(model => finiteScore(model.metrics.mAP_50) !== undefined)) return "mAP_50";
  if (run.problemType === "regression" || run.problemType === "forecasting") return "r2";
  if (run.problemType === "clustering") return "silhouette";
  return "accuracy";
}

export function modelMetric(model: ModelResult | undefined, key: string) {
  return model?.status === "trained" ? finiteScore(model.metrics[key]) : undefined;
}

export function measuredScore(model: ModelResult | undefined, key: ScoreKey) {
  if (model?.status !== "trained") return undefined;
  if (model.reportedScores) return finiteScore(model.reportedScores[key]);
  // Older caches used zero as a missing-field default.
  const value = finiteScore(model[key]);
  return value === 0 ? undefined : value;
}

export function evaluationScores(run: TrainingRun, model: ModelResult | undefined) {
  const primary = modelMetric(model, runMetric(run));
  const train = run.problemType === "clustering" ? undefined : measuredScore(model, "trainScore");
  const cv = measuredScore(model, "cvScore");
  const std = measuredScore(model, "cvStd");
  const folds = model?.params?.cv_folds_evaluated;
  const verifiedCV = typeof folds === "number" && folds >= 2;
  const canShowCV = run.problemType !== "vision" && run.problemType !== "clustering" &&
    (verifiedCV || (folds == null && cv !== undefined && ((std ?? 0) > 0 || (primary !== undefined && cv !== primary))));
  return { primary, train, cv: canShowCV ? cv : undefined, cvStd: canShowCV ? std : undefined };
}

export function rankModels(run: TrainingRun) {
  const key = runMetric(run);
  return [...run.models].sort((a, b) => {
    const difference = (modelMetric(b, key) ?? -Infinity) - (modelMetric(a, key) ?? -Infinity);
    return difference || Number(b.isBest || b.id === run.bestModelId) - Number(a.isBest || a.id === run.bestModelId);
  });
}

export function recommendedModel(run: TrainingRun) {
  return rankModels(run).find(model => modelMetric(model, runMetric(run)) !== undefined);
}

export function displayScore(value: unknown, digits = 4) {
  return finiteScore(value)?.toFixed(digits) ?? "—";
}

export function durationLabel(milliseconds: unknown) {
  const duration = finiteScore(milliseconds);
  if (duration == null || duration < 0) return "—";
  if (duration < 1000) return `${Math.round(duration)} ms`;
  if (duration < 60_000) return `${(duration / 1000).toFixed(2)} s`;
  return `${Math.floor(duration / 60_000)}m ${Math.floor(duration / 1000) % 60}s`;
}

export function runDuration(run: TrainingRun) {
  if (run.durationMs && run.durationMs > 0) return run.durationMs;
  if ((!run.status || run.status === "completed") && run.startedAt && run.completedAt > run.startedAt) {
    return run.completedAt - run.startedAt;
  }
  return undefined;
}

export function scoreContext(run: TrainingRun) {
  if (run.problemType === "vision") return "Validation holdout";
  if (run.problemType === "clustering") return "Dataset evaluation";
  return "Held-out test";
}
