"use client";

import { useState } from "react";
import { useAutoSage } from "@/lib/store";
import { Sparkles, Plus, Trash2, Database, FileText } from "lucide-react";

export function ProjectList() {
  const { projects, createProject, deleteProject, selectProject } = useAutoSage();
  const [newName, setNewName] = useState("");

  const handleCreate = async () => {
    const name = newName.trim() || `Project ${projects.length + 1}`;
    await createProject(name);
    setNewName("");
  };

  return (
    <div className="min-h-screen w-screen bg-white flex flex-col items-center justify-center px-6 py-12">
      <div className="w-full max-w-2xl space-y-8">
        <div className="text-center space-y-3">
          <div className="inline-flex items-center justify-center w-12 h-12 rounded-lg bg-stone-900">
            <Sparkles className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-2xl font-semibold tracking-tight">AutoSage Data</h1>
            <p className="text-sm text-stone-500">Open-Source Data Intelligence & MLOps Workbench</p>
          </div>
          <p className="text-xs text-stone-400 max-w-md mx-auto leading-relaxed">
            Upload a dataset to profile, clean, engineer features, run AutoML, explain predictions, deploy REST endpoints, and monitor drift.
          </p>
        </div>

        <div className="space-y-3">
          <label className="text-xs font-medium text-stone-600">Create your first project</label>
          <div className="flex gap-2">
            <input
              type="text"
              value={newName}
              onChange={e => setNewName(e.target.value)}
              onKeyDown={e => e.key === "Enter" && handleCreate()}
              placeholder="Project name (e.g. Customer Churn Analysis)"
              className="flex-1 px-3 py-2 text-sm border border-stone-300 rounded-md focus:outline-none focus:ring-1 focus:ring-stone-900"
            />
            <button
              onClick={handleCreate}
              className="px-4 py-2 text-sm bg-stone-900 text-white rounded-md hover:bg-stone-800 flex items-center gap-1.5"
            >
              <Plus className="w-4 h-4" />
              Create
            </button>
          </div>
        </div>

        {projects.length > 0 && (
          <div className="space-y-2">
            <label className="text-xs font-medium text-stone-600">Or open an existing project</label>
            <div className="border border-stone-200 rounded-md divide-y divide-stone-100">
              {projects.map(p => (
                <div key={p.id} className="flex items-center gap-3 p-3 hover:bg-stone-50 group">
                  <button
                    onClick={() => selectProject(p.id)}
                    className="flex-1 flex items-center gap-3 text-left"
                  >
                    {p.source ? (
                      <Database className="w-4 h-4 text-stone-500" />
                    ) : (
                      <FileText className="w-4 h-4 text-stone-400" />
                    )}
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium truncate">{p.name}</p>
                      <p className="text-[11px] text-stone-400">
                        {p.source ? `${p.source.rowCount.toLocaleString()} rows · ${p.source.colCount} cols` : "no data yet"} · stage: {p.currentStage}
                      </p>
                    </div>
                  </button>
                  <button
                    onClick={() => deleteProject(p.id)}
                    className="opacity-0 group-hover:opacity-100 p-1 hover:bg-stone-200 rounded"
                  >
                    <Trash2 className="w-3.5 h-3.5 text-stone-500" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="text-center text-[11px] text-stone-400 leading-relaxed">
          <p>Powered by FastAPI, Polars, DuckDB, Scikit-Learn, LightGBM, and XGBoost.</p>
        </div>
      </div>
    </div>
  );
}
