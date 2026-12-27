"use client";

import {
  Upload,
  Database,
  ArrowRight,
  Brain,
  BarChart3,
  Rocket,
  Activity,
  FolderOpen,
  GitBranch,
  Search,
  Sparkles,
} from "lucide-react";
import type { Project } from "@/lib/types";
import { STAGE_NAMES } from "@/lib/store";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

interface HomeDashboardProps {
  projects?: Project[];
  onNewDataset?: () => void;
  onOpenProject?: (projectId: string) => void;
  onOpenProjectDag?: (projectId: string) => void;
  onOpenMlOps?: () => void;
  onOpenLlmOps?: () => void;
  onOpenCommandPalette?: () => void;
}

const DRIFT_BADGE: Record<string, string> = {
  none: "bg-emerald-50 text-emerald-700 border-emerald-200",
  low: "bg-amber-50 text-amber-700 border-amber-200",
  medium: "bg-orange-50 text-orange-700 border-orange-200",
  high: "bg-rose-50 text-rose-700 border-rose-200",
};

export function HomeDashboard({
  projects = [],
  onNewDataset,
  onOpenProject,
  onOpenProjectDag,
  onOpenMlOps,
  onOpenLlmOps,
  onOpenCommandPalette,
}: HomeDashboardProps) {
  const totalPredictions = projects.reduce(
    (sum, p) => sum + p.deployments.reduce((acc, d) => acc + (d.predictionCount || 0), 0),
    0
  );
  const totalRuns = projects.reduce(
    (sum, p) => sum + (p.trainingRuns?.length || (p.trainingRun ? 1 : 0)),
    0
  );

  return (
    <div className="min-h-full bg-stone-50/50 p-6 md:p-10 space-y-8 max-w-7xl mx-auto">
      {/* 1. STUDIO LAUNCHPAD HEADER */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200/80 pb-6">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
              Unified Data Intelligence, MLOps & LLM Studio
            </span>
            <span className="text-slate-300">•</span>
            <Badge variant="outline" className="text-[10px] font-mono border-slate-300 text-slate-700 bg-white">
              AutoSage Data v{process.env.NEXT_PUBLIC_APP_VERSION || "0.5.0"}
            </Badge>
          </div>
          <h1 className="text-2xl md:text-3xl font-semibold tracking-tight text-slate-900 flex items-center gap-2 flex-wrap">
            AutoSage Data Studio
            <span className="text-sm font-normal text-slate-500 tracking-normal border-l border-slate-200 pl-2 ml-1">
              Lineage DAGs, Experiment Compare, Batch Serving & AI Security
            </span>
          </h1>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          {onOpenCommandPalette && (
            <Button
              onClick={onOpenCommandPalette}
              variant="outline"
              className="text-xs gap-2 border-slate-300 bg-white text-slate-600 hover:bg-slate-100"
            >
              <Search className="w-3.5 h-3.5" />
              <span>Command Bar</span>
              <kbd className="px-1.5 py-0.5 text-[10px] font-mono bg-stone-100 border border-stone-200 rounded">
                ⌘K
              </kbd>
            </Button>
          )}
          <Button
            onClick={onNewDataset}
            className="bg-slate-900 hover:bg-slate-800 text-white text-xs gap-1.5 shadow-sm"
          >
            <Upload className="w-3.5 h-3.5" />
            New Dataset Project
          </Button>
          <Button
            onClick={onOpenMlOps}
            variant="outline"
            className="text-xs gap-1.5 border-slate-300 hover:bg-slate-100 bg-white"
          >
            <Database className="w-3.5 h-3.5 text-indigo-600" />
            Open Studio
          </Button>
          {onOpenLlmOps && (
            <Button
              onClick={onOpenLlmOps}
              variant="outline"
              className="text-xs gap-1.5 border-indigo-200 hover:bg-indigo-50 text-indigo-700 bg-white"
            >
              <Sparkles className="w-3.5 h-3.5" />
              LLM Ops
            </Button>
          )}
        </div>
      </div>

      {/* LIVE WORKSPACE KPI STRIP */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <div className="bi-card p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Projects</p>
          <p className="text-2xl font-bold text-slate-900 bi-kpi-value mt-1">{projects.length}</p>
        </div>
        <div className="bi-card p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Experiment Runs</p>
          <p className="text-2xl font-bold text-indigo-600 bi-kpi-value mt-1">{totalRuns}</p>
        </div>
        <div className="bi-card p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Active Endpoints</p>
          <p className="text-2xl font-bold text-emerald-600 bi-kpi-value mt-1">
            {projects.reduce((acc, p) => acc + p.deployments.filter(d => d.status === "active").length, 0)}
          </p>
        </div>
        <div className="bi-card p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Served Predictions</p>
          <p className="text-2xl font-bold text-slate-900 bi-kpi-value mt-1">{totalPredictions.toLocaleString()}</p>
        </div>
        <div className="bi-card p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Registered Versions</p>
          <p className="text-2xl font-bold text-slate-900 bi-kpi-value mt-1">
            {projects.reduce((acc, p) => acc + (p.registeredModels || []).reduce((m, rm) => m + rm.versions.length, 0), 0)}
          </p>
        </div>
      </div>

      {/* 2. PROJECT HEALTH MATRIX & QUICK RESUME */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
            Workspace Projects ({projects.length})
          </h2>
          {projects.length > 0 && (
            <span className="text-[11px] text-stone-400">
              Resume any lifecycle stage or inspect its live lineage DAG
            </span>
          )}
        </div>

        {projects.length === 0 ? (
          <div className="border border-stone-200 rounded-xl bg-white p-12 text-center flex flex-col items-center justify-center space-y-3">
            <div className="w-12 h-12 rounded-full bg-stone-100 flex items-center justify-center text-stone-400">
              <Activity className="w-6 h-6" />
            </div>
            <div className="max-w-md space-y-1">
              <h3 className="text-sm font-medium text-stone-900">No projects yet</h3>
              <p className="text-xs text-stone-500 leading-relaxed">
                Upload a dataset or connect Postgres/MySQL/S3 to launch profiling, AutoML + Optuna training, interactive lineage DAGs, and batch serving.
              </p>
            </div>
            <div className="pt-2">
              <Button
                onClick={onNewDataset}
                size="sm"
                className="text-xs bg-stone-900 hover:bg-stone-800 text-white"
              >
                Create First Project
              </Button>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3.5">
            {projects.map((p) => {
              const runs = p.trainingRuns?.length ? p.trainingRuns : p.trainingRun ? [p.trainingRun] : [];
              const latestRun = runs[0];
              const bestModel = latestRun?.models.find(m => m.isBest) || latestRun?.models[0];
              const activeDeps = p.deployments.filter(d => d.status === "active");
              const latestDrift = p.driftReports[0];
              const completedCount = p.stages.filter(s => s.status === "completed").length;

              return (
                <div
                  key={p.id}
                  className="border border-stone-200 rounded-xl bg-white p-4 hover:border-stone-400 hover:shadow-sm transition flex flex-col justify-between space-y-3"
                >
                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <button
                        onClick={() => onOpenProject?.(p.id)}
                        className="flex items-center gap-2 min-w-0 text-left group"
                      >
                        <FolderOpen className="w-4 h-4 text-indigo-600 shrink-0" />
                        <span className="text-sm font-semibold text-stone-900 truncate group-hover:underline">
                          {p.name}
                        </span>
                      </button>
                      <Badge variant="outline" className="text-[10px] font-mono shrink-0">
                        {STAGE_NAMES[p.currentStage]} ({completedCount}/10)
                      </Badge>
                    </div>

                    <p className="text-xs text-stone-500 truncate">
                      {p.source
                        ? `${p.source.name} • ${p.source.rowCount.toLocaleString()} rows × ${p.source.colCount} cols`
                        : "No dataset attached yet"}
                    </p>

                    <div className="flex flex-wrap gap-1.5 pt-1">
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-stone-100 text-stone-700">
                        {runs.length} run{runs.length !== 1 ? "s" : ""}
                      </span>
                      {bestModel && (
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-indigo-50 text-indigo-700">
                          {bestModel.algorithm}: {bestModel.testScore.toFixed(3)}
                        </span>
                      )}
                      {activeDeps.length > 0 && (
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-50 text-emerald-700">
                          {activeDeps.length} live API
                        </span>
                      )}
                      {latestDrift && (
                        <span
                          className={`text-[10px] font-mono px-2 py-0.5 rounded border ${
                            DRIFT_BADGE[latestDrift.predictionDrift?.driftLevel || (latestDrift.driftDetected ? "medium" : "none")] || DRIFT_BADGE.none
                          }`}
                        >
                          drift: {latestDrift.predictionDrift?.driftLevel || (latestDrift.driftDetected ? "detected" : "none")}
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="pt-2 border-t border-stone-100 flex items-center justify-between gap-2">
                    <button
                      onClick={() => onOpenProject?.(p.id)}
                      className="text-[11px] font-medium text-stone-800 hover:text-indigo-700 flex items-center gap-1"
                    >
                      Open Studio <ArrowRight className="w-3 h-3" />
                    </button>
                    {onOpenProjectDag && (
                      <button
                        onClick={() => onOpenProjectDag(p.id)}
                        className="text-[11px] font-medium text-indigo-600 hover:text-indigo-800 flex items-center gap-1 px-2 py-0.5 rounded hover:bg-indigo-50"
                      >
                        <GitBranch className="w-3 h-3" /> Lineage DAG
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* 3. CORE LIFECYCLE WORKFLOWS */}
      <div className="space-y-3">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
          Platform Capabilities
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div
            onClick={onNewDataset}
            className="group border border-stone-200 rounded-xl bg-white p-5 hover:border-stone-400 hover:shadow-md transition cursor-pointer flex flex-col justify-between space-y-4"
          >
            <div className="space-y-2.5">
              <div className="w-9 h-9 rounded-lg bg-stone-100 group-hover:bg-stone-900 group-hover:text-white flex items-center justify-center transition text-stone-800">
                <BarChart3 className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-stone-900 flex items-center justify-between">
                  SQL Joins, Cleaning & BI
                  <ArrowRight className="w-4 h-4 text-stone-400 group-hover:translate-x-0.5 transition" />
                </h3>
                <p className="text-xs text-stone-500 mt-1 leading-relaxed">
                  Ingest files or encrypted DB connectors with SHA-256 cached profiling, Polars feature transforms, and multi-table joins.
                </p>
              </div>
            </div>
            <div className="pt-2 border-t border-stone-100 text-[11px] text-stone-500 font-medium">
              Source → Profile → Refine → Compose → Discover
            </div>
          </div>

          <div
            onClick={onOpenMlOps}
            className="group border border-stone-200 rounded-xl bg-white p-5 hover:border-stone-400 hover:shadow-md transition cursor-pointer flex flex-col justify-between space-y-4"
          >
            <div className="space-y-2.5">
              <div className="w-9 h-9 rounded-lg bg-stone-100 group-hover:bg-stone-900 group-hover:text-white flex items-center justify-center transition text-stone-800">
                <Brain className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-stone-900 flex items-center justify-between">
                  AutoML, Optuna & PyTorch DL/YOLO
                  <ArrowRight className="w-4 h-4 text-stone-400 group-hover:translate-x-0.5 transition" />
                </h3>
                <p className="text-xs text-stone-500 mt-1 leading-relaxed">
                  Train leak-free Sklearn, LightGBM, XGBoost, Optuna HPO, PyTorch Tabular MLP, ResNet, and YOLO models with MLflow tracking.
                </p>
              </div>
            </div>
            <div className="pt-2 border-t border-stone-100 text-[11px] text-stone-500 font-medium">
              Train → Interpret → Side-by-Side Diff
            </div>
          </div>

          <div
            onClick={onOpenMlOps}
            className="group border border-stone-200 rounded-xl bg-white p-5 hover:border-stone-400 hover:shadow-md transition cursor-pointer flex flex-col justify-between space-y-4"
          >
            <div className="space-y-2.5">
              <div className="w-9 h-9 rounded-lg bg-stone-100 group-hover:bg-stone-900 group-hover:text-white flex items-center justify-center transition text-stone-800">
                <Rocket className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-stone-900 flex items-center justify-between">
                  Batch Serving, Governance & SDK
                  <ArrowRight className="w-4 h-4 text-stone-400 group-hover:translate-x-0.5 transition" />
                </h3>
                <p className="text-xs text-stone-500 mt-1 leading-relaxed">
                  Micro-batch REST endpoints, ONNX runtime export, approval gates, PSI drift auto-retrain, and `@pipeline`/`@step` Python SDK.
                </p>
              </div>
            </div>
            <div className="pt-2 border-t border-stone-100 text-[11px] text-stone-500 font-medium">
              Deploy → Monitor → Evolve
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
