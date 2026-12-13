"use client";

import {
  Sparkles,
  Upload,
  Database,
  ArrowRight,
  Brain,
  BarChart3,
  Rocket,
  Activity,
  FolderOpen,
} from "lucide-react";
import type { Project } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

interface HomeDashboardProps {
  projects?: Project[];
  onNewDataset?: () => void;
  onOpenProject?: (projectId: string) => void;
  onOpenMlOps?: () => void;
}

export function HomeDashboard({
  projects = [],
  onNewDataset,
  onOpenProject,
  onOpenMlOps,
}: HomeDashboardProps) {
  return (
    <div className="min-h-full bg-stone-50/50 p-6 md:p-10 space-y-8 max-w-7xl mx-auto">
      {/* 1. WELCOME HEADER */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200/80 pb-6">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
              Enterprise BI & MLOps Studio
            </span>
            <span className="text-slate-300">•</span>
            <Badge variant="outline" className="text-[10px] font-mono border-slate-300 text-slate-700 bg-white">
              Zedda Data v0.4.0
            </Badge>
          </div>
          <h1 className="text-2xl md:text-3xl font-semibold tracking-tight text-slate-900 flex items-center gap-2">
            AutoSage Data
            <span className="text-sm font-normal text-slate-500 tracking-normal border-l border-slate-200 pl-2 ml-1">
              Data Intelligence, Neural Nets & Model Governance
            </span>
          </h1>
        </div>

        <div className="flex items-center gap-2">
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
        </div>
      </div>

      {/* LIVE WORKSPACE KPI STRIP */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bi-card p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Projects</p>
          <p className="text-2xl font-bold text-slate-900 bi-kpi-value mt-1">{projects.length}</p>
        </div>
        <div className="bi-card p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Trained Pipelines</p>
          <p className="text-2xl font-bold text-indigo-600 bi-kpi-value mt-1">
            {projects.filter(p => Boolean(p.trainingRun)).length}
          </p>
        </div>
        <div className="bi-card p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Active Endpoints</p>
          <p className="text-2xl font-bold text-emerald-600 bi-kpi-value mt-1">
            {projects.reduce((acc, p) => acc + p.deployments.filter(d => d.status === "active").length, 0)}
          </p>
        </div>
        <div className="bi-card p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">Registered Versions</p>
          <p className="text-2xl font-bold text-slate-900 bi-kpi-value mt-1">
            {projects.reduce((acc, p) => acc + (p.registeredModels || []).reduce((m, rm) => m + rm.versions.length, 0), 0)}
          </p>
        </div>
      </div>

      {/* 2. QUICK ACTIONS */}
      <div className="space-y-3">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
          Core Lifecycle Capabilities
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div
            onClick={onNewDataset}
            className="group border border-stone-200 rounded-xl bg-white p-5 hover:border-stone-400 hover:shadow-md transition cursor-pointer flex flex-col justify-between space-y-4"
          >
            <div className="space-y-3">
              <div className="w-10 h-10 rounded-lg bg-stone-100 group-hover:bg-stone-900 group-hover:text-white flex items-center justify-center transition text-stone-800">
                <BarChart3 className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-stone-900 flex items-center justify-between">
                  Data Profiling & Analytics
                  <ArrowRight className="w-4 h-4 text-stone-400 group-hover:translate-x-0.5 transition" />
                </h3>
                <p className="text-xs text-stone-500 mt-1 leading-relaxed">
                  Ingest CSV, Parquet, Excel, or JSON. Run automated schema profiling, cleaning, feature engineering, and EDA.
                </p>
              </div>
            </div>
            <div className="pt-2 border-t border-stone-100 flex items-center justify-between text-[11px] text-stone-500 font-medium">
              <span>Source → Profile → Refine → Discover</span>
              <span className="text-stone-900 font-semibold group-hover:underline">Start →</span>
            </div>
          </div>

          <div
            onClick={onOpenMlOps}
            className="group border border-stone-200 rounded-xl bg-white p-5 hover:border-stone-400 hover:shadow-md transition cursor-pointer flex flex-col justify-between space-y-4"
          >
            <div className="space-y-3">
              <div className="w-10 h-10 rounded-lg bg-stone-100 group-hover:bg-stone-900 group-hover:text-white flex items-center justify-center transition text-stone-800">
                <Brain className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-stone-900 flex items-center justify-between">
                  AutoML & Interpretability
                  <ArrowRight className="w-4 h-4 text-stone-400 group-hover:translate-x-0.5 transition" />
                </h3>
                <p className="text-xs text-stone-500 mt-1 leading-relaxed">
                  Train Scikit-Learn, LightGBM, and XGBoost pipelines with zero preprocessing leakage and inspect model behavior.
                </p>
              </div>
            </div>
            <div className="pt-2 border-t border-stone-100 flex items-center justify-between text-[11px] text-stone-500 font-medium">
              <span>Train → Interpret</span>
              <span className="text-stone-900 font-semibold group-hover:underline">Open →</span>
            </div>
          </div>

          <div
            onClick={onOpenMlOps}
            className="group border border-stone-200 rounded-xl bg-white p-5 hover:border-stone-400 hover:shadow-md transition cursor-pointer flex flex-col justify-between space-y-4"
          >
            <div className="space-y-3">
              <div className="w-10 h-10 rounded-lg bg-stone-100 group-hover:bg-stone-900 group-hover:text-white flex items-center justify-center transition text-stone-800">
                <Rocket className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-stone-900 flex items-center justify-between">
                  Deploy, Monitor & Export
                  <ArrowRight className="w-4 h-4 text-stone-400 group-hover:translate-x-0.5 transition" />
                </h3>
                <p className="text-xs text-stone-500 mt-1 leading-relaxed">
                  Serve REST prediction endpoints with API keys, monitor PSI feature drift, retrain, or export standalone Python code.
                </p>
              </div>
            </div>
            <div className="pt-2 border-t border-stone-100 flex items-center justify-between text-[11px] text-stone-500 font-medium">
              <span>Deploy → Monitor → Evolve</span>
              <span className="text-stone-900 font-semibold group-hover:underline">Open →</span>
            </div>
          </div>
        </div>
      </div>

      {/* 3. EXISTING PROJECTS */}
      <div className="space-y-3">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-stone-500">
          Your Projects ({projects.length})
        </h2>
        {projects.length === 0 ? (
          <div className="border border-stone-200 rounded-xl bg-white p-12 text-center flex flex-col items-center justify-center space-y-3">
            <div className="w-12 h-12 rounded-full bg-stone-100 flex items-center justify-center text-stone-400">
              <Activity className="w-6 h-6" />
            </div>
            <div className="max-w-md space-y-1">
              <h3 className="text-sm font-medium text-stone-900">No projects yet</h3>
              <p className="text-xs text-stone-500 leading-relaxed">
                Create your first dataset project to start profiling, cleaning, training AutoML models, and deploying REST endpoints.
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
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {projects.map((p) => (
              <button
                key={p.id}
                onClick={() => onOpenProject?.(p.id)}
                className="text-left border border-stone-200 rounded-xl bg-white p-4 hover:border-stone-400 transition space-y-2"
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 min-w-0">
                    <FolderOpen className="w-4 h-4 text-stone-500 shrink-0" />
                    <span className="text-sm font-semibold text-stone-900 truncate">{p.name}</span>
                  </div>
                  <Badge variant="outline" className="text-[10px] font-mono">
                    {p.currentStage}
                  </Badge>
                </div>
                <p className="text-xs text-stone-500">
                  {p.source
                    ? `${p.source.name} (${p.source.rowCount.toLocaleString()} rows × ${p.source.colCount} cols)`
                    : "No dataset uploaded yet"}
                </p>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
