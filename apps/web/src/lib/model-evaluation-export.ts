import type { Project, TrainingRun } from "./types";
import { downloadFile, fileName } from "./report-export";
import { evaluationScores, finiteScore, measuredScore, metricLabel, rankModels, recommendedModel, runDuration, runMetric, scoreContext } from "./model-evaluation";

export async function downloadEvaluation(project: Project, run: TrainingRun) {
  const { Workbook } = await import("exceljs");
  const workbook = new Workbook();
  const metric = runMetric(run);
  const summary = workbook.addWorksheet("Run");
  summary.columns = [{ width: 24 }, { width: 52 }];
  summary.addRows([
    ["Project", project.name], ["Run ID", run.id], ["Dataset ID", run.datasetVersionId],
    ["Problem", run.problemType], ["Target", run.targetColumn || "—"], ["Evaluation", scoreContext(run)],
    ["Primary metric", metricLabel(metric)], ["Recommended model", recommendedModel(run)?.name ?? "—"],
    ["Run duration (ms)", runDuration(run) ?? null],
  ]);
  summary.getColumn(1).font = { bold: true };
  const scores = workbook.addWorksheet("Leaderboard", { views: [{ state: "frozen", ySplit: 1 }] });
  const allMetricKeys = [...new Set(run.models.flatMap(model => Object.keys(model.metrics)))];
  scores.columns = [{ width: 35 }, ...Array.from({ length: 7 + allMetricKeys.length }, () => ({ width: 21 }))];
  const headings = scores.addRow(["Model", "Algorithm", "Status", "Primary score", "Train score", "CV", "CV spread", "Fit time (ms)", ...allMetricKeys.map(metricLabel)]);
  headings.font = { bold: true, color: { argb: "FFFFFFFF" } };
  headings.fill = { type: "pattern", pattern: "solid", fgColor: { argb: "FF243B62" } };
  rankModels(run).forEach(model => {
    const evaluation = evaluationScores(run, model);
    scores.addRow([model.name, model.algorithm, model.status, evaluation.primary ?? null, evaluation.train ?? null,
      evaluation.cv ?? null, evaluation.cvStd ?? null, measuredScore(model, "fitTimeMs") ?? null,
      ...allMetricKeys.map(key => finiteScore(model.metrics[key]) ?? null)]);
  });
  scores.autoFilter = { from: { row: 1, column: 1 }, to: { row: run.models.length + 1, column: headings.cellCount } };
  const buffer = await workbook.xlsx.writeBuffer();
  downloadFile(new Blob([new Uint8Array(buffer).buffer], { type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" }),
    `${fileName(project.name)}-model-evaluation.xlsx`);
}
