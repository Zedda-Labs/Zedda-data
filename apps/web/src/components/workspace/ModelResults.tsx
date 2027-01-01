"use client";

import { useState } from "react";
import { ArrowDown, ArrowUp, Download, Loader2, Trophy } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ExplainabilityView } from "./stages/InterpretStage";
import {
  displayScore, durationLabel, evaluationScores, finiteScore, measuredScore, metricLabel,
  modelMetric, rankModels, recommendedModel, runDuration, runMetric, scoreContext,
} from "@/lib/model-evaluation";
import type { ModelResult, Project, TrainingRun } from "@/lib/types";

type SortColumn = "score" | "time";

export function ModelResults({ project, run, onExplain, onOpenRegistry, onOpenDeploy }: {
  project: Project;
  run: TrainingRun;
  onExplain: (model: ModelResult) => Promise<void>;
  onOpenRegistry: () => void;
  onOpenDeploy: () => void;
}) {
  const [selected, setSelected] = useState<string>();
  const [sort, setSort] = useState<{ column: SortColumn; descending: boolean }>({ column: "score", descending: true });
  const [chart, setChart] = useState<SortColumn>("score");
  const [busyModel, setBusyModel] = useState<string>();
  const [evaluationError, setEvaluationError] = useState<{ id: string; message: string }>();
  const [exportState, setExportState] = useState<{ busy: boolean; message?: string; error?: boolean }>({ busy: false });
  const metric = runMetric(run);
  const label = metricLabel(metric);
  const context = scoreContext(run);
  const ranked = rankModels(run);
  const best = recommendedModel(run);
  const model = ranked.find(candidate => candidate.id === selected) ?? best ?? ranked[0];
  const diagnostics = model ? project.explainability?.[model.id] : undefined;
  const fitTime = (candidate: ModelResult) => measuredScore(candidate, "fitTimeMs");
  const sortValue = (candidate: ModelResult) => sort.column === "score" ? modelMetric(candidate, metric) : fitTime(candidate);
  const leaderboard = [...ranked].sort((a, b) => {
    const aValue = sortValue(a);
    const bValue = sortValue(b);
    if (aValue === undefined || bValue === undefined) return Number(aValue === undefined) - Number(bValue === undefined);
    return sort.descending ? bValue - aValue : aValue - bValue;
  });
  const chartRows = (chart === "score" ? ranked : [...ranked].sort((a, b) => (fitTime(a) ?? Infinity) - (fitTime(b) ?? Infinity)))
    .flatMap(candidate => {
      const value = chart === "score" ? modelMetric(candidate, metric) : fitTime(candidate);
      return value === undefined ? [] : [{ id: candidate.id, name: candidate.name, value }];
    });
  const additional = (run.problemType === "regression" ? ["rmse", "mae"] : run.problemType === "clustering" ? ["inertia"] :
    ["precision", "recall", "f1", "roc_auc", "pr_auc", "meanIoU"])
    .filter(key => ranked.some(candidate => modelMetric(candidate, key) !== undefined));
  const versions = model ? (project.registeredModels ?? []).flatMap(entry => entry.versions
    .filter(version => version.modelArtifactId === model.id)
    .map(version => ({ ...version, registryName: entry.name }))) : [];
  const endpoints = model ? project.deployments.filter(deployment => deployment.modelId === model.id ||
    versions.some(version => version.id === deployment.modelVersionId || version.deploymentId === deployment.id)) : [];
  const epochHistory = model?.trainingHistory ?? [];

  function changeSort(column: SortColumn) {
    setSort(current => ({ column, descending: column === current.column ? !current.descending : column === "score" }));
  }

  async function evaluate(candidate: ModelResult) {
    setBusyModel(candidate.id);
    setEvaluationError(undefined);
    try {
      await onExplain(candidate);
    } catch (error) {
      setEvaluationError({ id: candidate.id, message: error instanceof Error ? error.message : "Could not load evaluation." });
    } finally {
      setBusyModel(undefined);
    }
  }

  async function saveEvaluation() {
    setExportState({ busy: true });
    try {
      const { downloadEvaluation } = await import("@/lib/model-evaluation-export");
      await downloadEvaluation(project, run);
      setExportState({ busy: false, message: "Download started." });
    } catch (error) {
      setExportState({ busy: false, error: true, message: error instanceof Error ? error.message : "Could not download evaluation." });
    }
  }

  return (
    <section aria-labelledby="model-results" className="min-w-0 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 id="model-results" className="text-lg font-semibold">Model results</h3>
          <p className="mt-0.5 text-xs text-muted-foreground">
            {context} · {run.targetColumn || (run.problemType === "clustering" ? "Unsupervised" : run.problemType === "vision" ? "Image evaluation" : "Target unavailable")}
            {runDuration(run) !== undefined && ` · ${durationLabel(runDuration(run))} run time`}
            {run.cacheHit && " · Cached run"}
          </p>
        </div>
        <div className="space-y-1">
          <Button size="sm" variant="outline" disabled={!run.models.length || exportState.busy} onClick={() => void saveEvaluation()}>
            {exportState.busy ? <Loader2 className="motion-safe:animate-spin" /> : <Download />}Download evaluation
          </Button>
          {exportState.message && <p role={exportState.error ? "alert" : "status"} className={`text-xs ${exportState.error ? "text-destructive" : "text-muted-foreground"}`}>{exportState.message}</p>}
        </div>
      </div>
      {run.status === "failed" && <p role="alert" className="rounded-md border border-destructive/25 bg-card p-3 text-sm text-destructive">{run.error || "The training run failed."}</p>}
      {best ? (
        <div className="bi-card grid items-center gap-4 border-l-4 border-l-primary p-4 sm:grid-cols-[minmax(0,1fr)_auto] sm:p-5">
          <div className="min-w-0">
            <p className="flex items-center gap-2 text-xs font-medium text-primary"><Trophy aria-hidden="true" className="size-4" />Recommended model</p>
            <button type="button" className="mt-1 block max-w-full truncate rounded text-left text-xl font-semibold hover:text-primary"
              onClick={() => setSelected(best.id)}>{best.name}</button>
            <p className="mt-1 text-xs text-muted-foreground">
              {ranked.filter(candidate => modelMetric(candidate, metric) !== undefined).length > 1
                ? `Highest reported ${label} in this run.` : `Reported ${label} from this run.`}
              {best.isOverfit && " The engine flagged a training-to-evaluation gap."}
            </p>
          </div>
          <dl className="grid grid-cols-2 gap-4 sm:gap-6">
            <div><dt className="text-xs font-medium text-muted-foreground">{label}</dt><dd className="bi-kpi-value mt-1 text-xl font-semibold">{displayScore(modelMetric(best, metric))}</dd></div>
            <div><dt className="text-xs font-medium text-muted-foreground">Fit time</dt><dd className="bi-kpi-value mt-1 text-xl font-semibold">{durationLabel(fitTime(best))}</dd></div>
          </dl>
        </div>
      ) : (
        <p className="bi-card p-4 text-sm text-muted-foreground">No measured {label} is available for a recommendation.</p>
      )}

      {ranked.length > 0 && (
        <div className="bi-card min-w-0 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3">
            <h4 className="text-sm font-semibold">Leaderboard <span className="text-xs font-normal text-muted-foreground">· {ranked.length} models</span></h4>
            <div className="flex gap-1" aria-label="Chart metric">
              <Button size="sm" variant={chart === "score" ? "secondary" : "ghost"} aria-pressed={chart === "score"} onClick={() => setChart("score")}>{label}</Button>
              <Button size="sm" variant={chart === "time" ? "secondary" : "ghost"} aria-pressed={chart === "time"} onClick={() => setChart("time")}>Fit time</Button>
            </div>
          </div>
          {chartRows.length > 0 ? (
            <div role="group" aria-label={chart === "score" ? `${label} by model` : "Fit time by model"} className="p-2 sm:p-4">
              <ResponsiveContainer width="100%" height={Math.max(116, Math.min(chartRows.length, 10) * 30 + 25)}>
                <BarChart data={chartRows.slice(0, 10)} layout="vertical" margin={{ left: 4, right: 16 }}>
                  <CartesianGrid stroke="var(--border)" horizontal={false} strokeDasharray="3 4" />
                  <XAxis type="number" domain={chart === "time" ? [0, "auto"] : [(min: number) => Math.min(0, min), 1]}
                    tick={{ fontSize: 11 }} tickFormatter={value => chart === "time" ? durationLabel(value) : displayScore(value, 2)} />
                  <YAxis type="category" dataKey="name" width={130} interval={0} tickLine={false} tick={({ x, y, payload }) => {
                    const name = String(payload.value);
                    return (
                      <text x={x} y={y} dy=".32em" textAnchor="end" fill="var(--muted-foreground)" fontSize={11}>
                        <title>{name}</title>
                        {name.length > 22 ? `${name.slice(0, 21)}…` : name}
                      </text>
                    );
                  }} />
                  <Tooltip formatter={value => [chart === "time" ? durationLabel(value) : displayScore(value), chart === "time" ? "Fit time" : label]} />
                  <Bar dataKey="value" barSize={14} radius={3} isAnimationActive={false}>
                    {chartRows.slice(0, 10).map(row => <Cell key={row.id} fill={row.id === best?.id ? "var(--primary)" : "#8295b3"} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              {chartRows.length > 10 && <p className="px-2 text-xs text-muted-foreground">Showing the first 10. The table includes all models.</p>}
            </div>
          ) : <p className="px-4 py-3 text-sm text-muted-foreground">No measured values for this chart.</p>}
          <div className="overflow-x-auto border-t focus-visible:-outline-offset-2" role="region" aria-label="Model leaderboard table" tabIndex={0}>
            <table className="w-full whitespace-nowrap text-left text-xs">
              <thead className="bg-muted/70 text-muted-foreground">
                <tr>
                  <th scope="col" className="sticky left-0 z-10 border-r bg-muted px-3 py-2">Model</th>
                  {([["score", label], ["time", "Fit time"]] as const).map(([column, title]) => (
                    <th key={column} scope="col" className="px-3 py-2" aria-sort={sort.column === column ? sort.descending ? "descending" : "ascending" : undefined}>
                      <button type="button" onClick={() => changeSort(column)} className="inline-flex items-center gap-1 rounded font-semibold">
                        {title}{sort.column === column && (sort.descending ? <ArrowDown className="size-3" /> : <ArrowUp className="size-3" />)}
                      </button>
                    </th>
                  ))}
                  {run.problemType !== "clustering" && <th scope="col" className="px-3 py-2">{run.problemType === "vision" && metric === "mAP_50" ? "Train accuracy" : "Train"}</th>}
                  {run.problemType !== "vision" && run.problemType !== "clustering" && <th scope="col" className="px-3 py-2">CV</th>}
                  {additional.map(key => <th key={key} scope="col" className="px-3 py-2">{metricLabel(key)}</th>)}
                  <th scope="col" className="px-3 py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {leaderboard.map(candidate => {
                  const values = evaluationScores(run, candidate);
                  return (
                    <tr key={candidate.id} className={candidate.id === model?.id ? "bg-accent/60" : "hover:bg-muted/40"}>
                      <th scope="row" className={`sticky left-0 z-10 max-w-36 whitespace-normal break-words border-r px-3 py-2 ${candidate.id === model?.id ? "bg-accent" : "bg-card"}`}>
                        <button type="button" aria-pressed={candidate.id === model?.id} onClick={() => setSelected(candidate.id)}
                          className="block rounded text-left font-semibold hover:text-primary">{candidate.name}</button>
                        <span className="block font-normal text-muted-foreground">{candidate.framework || candidate.algorithm}</span>
                      </th>
                      <td className="px-3 py-2 tabular-nums">{displayScore(values.primary)}</td>
                      <td className="px-3 py-2 tabular-nums">{durationLabel(fitTime(candidate))}</td>
                      {run.problemType !== "clustering" && <td className="px-3 py-2 tabular-nums">{displayScore(values.train)}</td>}
                      {run.problemType !== "vision" && run.problemType !== "clustering" && (
                        <td className="px-3 py-2 tabular-nums">{displayScore(values.cv)}{values.cvStd !== undefined ? ` ± ${displayScore(values.cvStd)}` : ""}</td>
                      )}
                      {additional.map(key => <td key={key} className="px-3 py-2 tabular-nums">{displayScore(modelMetric(candidate, key))}</td>)}
                      <td className="px-3 py-2">
                        <Badge variant={candidate.status === "failed" ? "destructive" : "secondary"}>
                          {candidate.status === "failed" ? "Failed" : candidate.isOverfit ? "Overfit flag" : candidate.isUnderfit ? "Underfit flag" : "Trained"}
                        </Badge>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="px-4 py-2 text-xs text-muted-foreground">— means the metric was unavailable or could not be verified.</p>
        </div>
      )}

      {model && (
        <section aria-label={`Details for ${model.name}`} className="space-y-3">
          <div className="bi-card grid gap-4 p-4 lg:grid-cols-2">
            <div className="min-w-0 space-y-2">
              <h4 className="text-sm font-semibold">{model.name}</h4>
              <p className="text-xs text-muted-foreground">{model.algorithm}{model.framework && ` · ${model.framework}`}</p>
              <details className="text-xs">
                <summary className="cursor-pointer font-medium">Parameters and reported metrics</summary>
                <dl className="mt-2 flex flex-wrap gap-x-3 gap-y-1">
                  {Object.entries(model.metrics).map(([key, value]) => <div key={key}><dt className="inline text-muted-foreground">{metricLabel(key)} </dt><dd className="inline tabular-nums">{displayScore(value)}</dd></div>)}
                </dl>
                <pre className="mt-2 max-h-48 overflow-auto rounded border bg-muted/50 p-2">{JSON.stringify(model.optunaParams || model.params, null, 2)}</pre>
                {model.mlflowRunId && <p className="mt-2 break-all">MLflow run {model.mlflowRunId}</p>}
              </details>
              {model.error && <p role="alert" className="text-xs text-destructive">{model.error}</p>}
            </div>
            <div className="min-w-0 space-y-2">
              <h4 className="text-sm font-semibold">Registry and deployment</h4>
              <p className="break-words text-xs text-muted-foreground">
                {versions.length ? versions.map(version => `${version.registryName} v${version.version} · ${version.stage}`).join(" | ") : "No registered version for this model."}
              </p>
              <p className="break-words text-xs text-muted-foreground">
                {endpoints.length ? endpoints.map(endpoint => `${endpoint.stage || "production"} · ${endpoint.status.replaceAll("_", " ")}`).join(" | ") : "No deployment for this model."}
              </p>
              <div className="flex flex-wrap gap-2">
                <Button size="sm" variant="outline" onClick={onOpenRegistry}>Model registry</Button>
                <Button size="sm" variant="outline" onClick={onOpenDeploy}>Deploy and test</Button>
              </div>
            </div>
          </div>
          {epochHistory.length > 0 && (
            <div className="bi-card p-4" role="group" aria-label="Epoch history">
              <h4 className="text-sm font-semibold">Loss by epoch</h4>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={epochHistory} margin={{ top: 12, right: 12, left: 0 }}>
                  <CartesianGrid stroke="var(--border)" strokeDasharray="3 4" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} width={48} domain={["auto", "auto"]} />
                  <Tooltip /><Legend />
                  <Line dataKey="train_loss" name="Train loss" stroke="var(--primary)" strokeWidth={2} dot={false} isAnimationActive={false} />
                  {epochHistory.some(row => finiteScore(row.val_loss) !== undefined) && <Line dataKey="val_loss" name="Validation loss" stroke="#0e827b" strokeWidth={2} dot={false} isAnimationActive={false} />}
                </LineChart>
              </ResponsiveContainer>
              {epochHistory.some(row => finiteScore(row.val_metric) !== undefined) && (
                <div role="group" aria-label="Validation metric by epoch" className="mt-2 border-t pt-3">
                  <h5 className="text-xs font-medium text-muted-foreground">Reported validation metric by epoch</h5>
                  <ResponsiveContainer width="100%" height={160}>
                    <LineChart data={epochHistory} margin={{ top: 8, right: 12, left: 0 }}>
                      <CartesianGrid stroke="var(--border)" strokeDasharray="3 4" />
                      <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} width={48} domain={["auto", "auto"]} />
                      <Tooltip />
                      <Line dataKey="val_metric" name="Validation metric" stroke="#0e827b" strokeWidth={2} dot={false} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          )}
          <div className="bi-card flex flex-wrap items-center justify-between gap-3 p-4">
            <div>
              <h4 className="text-sm font-semibold">Evaluation and explanations</h4>
              <p className="mt-0.5 text-xs text-muted-foreground">
                {diagnostics ? `Diagnostics for ${model.name}`
                  : run.problemType === "vision" ? "No image evaluation details were stored for this model. Use Deploy and test for image predictions."
                  : model.status === "failed" ? "Evaluation is unavailable for a failed model."
                  : "Load the available diagnostics for this model."}
              </p>
            </div>
            {!diagnostics && run.problemType !== "vision" && model.status === "trained" && (
              <Button size="sm" disabled={Boolean(busyModel)} onClick={() => void evaluate(model)}>
                {busyModel === model.id && <Loader2 className="motion-safe:animate-spin" />}
                {busyModel === model.id ? "Loading evaluation…" : "Load evaluation"}
              </Button>
            )}
            {evaluationError?.id === model.id && <p role="alert" className="w-full text-sm text-destructive">{evaluationError.message}</p>}
          </div>
          {diagnostics && <ExplainabilityView explainability={diagnostics} problemType={run.problemType} />}
          <details className="bi-card p-4 text-xs">
            <summary className="cursor-pointer font-semibold">Run configuration</summary>
            <p className="mt-2 text-muted-foreground">
              {run.problemType} · {run.featureColumns.length} features
              {run.problemType !== "clustering" && ` · ${Math.round(run.testSize * 100)}% ${run.problemType === "vision" ? "validation holdout" : "test split"}`}
              {run.problemType !== "clustering" && run.problemType !== "vision" && ` · Requested CV folds: ${run.cvFolds}`}
            </p>
          </details>
        </section>
      )}
    </section>
  );
}
