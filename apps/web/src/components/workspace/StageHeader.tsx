"use client";

import { useAutoSage, STAGE_NAMES, STAGE_ORDER } from "@/lib/store";
import type { Project, StageId } from "@/lib/types";
import { ChevronRight, Activity, GitBranch, Layers2 } from "lucide-react";
import { cn } from "@/lib/utils";

interface StageHeaderProps {
  project: Project;
  studioMode?: "stage" | "lineage";
  onChangeStudioMode?: (mode: "stage" | "lineage") => void;
  cortexOpen?: boolean;
  onToggleCortex?: () => void;
}

export function StageHeader({
  project,
  studioMode = "stage",
  onChangeStudioMode,
  cortexOpen,
  onToggleCortex,
}: StageHeaderProps) {
  const { navigateStage } = useAutoSage();
  const stage = project.stages.find(s => s.id === project.currentStage);
  if (!stage) return null;

  const idx = STAGE_ORDER.indexOf(project.currentStage);
  const runsCount = project.trainingRuns?.length || (project.trainingRun ? 1 : 0);

  return (
    <div className="border-b border-stone-200 bg-white px-5 py-2.5 flex items-center gap-3 flex-wrap">
      {onChangeStudioMode && (
        <div className="inline-flex items-center rounded-md border border-stone-200 bg-stone-50 p-0.5 text-[11px] shrink-0">
          <button
            onClick={() => onChangeStudioMode("stage")}
            className={cn(
              "flex items-center gap-1 px-2.5 py-1 rounded font-medium transition",
              studioMode === "stage"
                ? "bg-white text-stone-900 shadow-xs"
                : "text-stone-500 hover:text-stone-800"
            )}
          >
            <Layers2 className="w-3 h-3" />
            Lifecycle Studio
          </button>
          <button
            onClick={() => onChangeStudioMode("lineage")}
            className={cn(
              "flex items-center gap-1 px-2.5 py-1 rounded font-medium transition",
              studioMode === "lineage"
                ? "bg-indigo-600 text-white shadow-xs"
                : "text-stone-500 hover:text-stone-800"
            )}
          >
            <GitBranch className="w-3 h-3" />
            Lineage DAG
          </button>
        </div>
      )}

      <div className="flex items-center gap-1 text-[11px] text-stone-400 overflow-x-auto min-w-0">
        {STAGE_ORDER.slice(0, idx + 1).map((s, i) => (
          <div key={s} className="flex items-center gap-1 shrink-0">
            {i > 0 && <ChevronRight className="w-3 h-3" />}
            <button
              onClick={() => {
                onChangeStudioMode?.("stage");
                navigateStage(s as StageId);
              }}
              className={
                i === idx && studioMode === "stage"
                  ? "text-stone-900 font-semibold"
                  : "hover:text-stone-700"
              }
            >
              {STAGE_NAMES[s]}
            </button>
          </div>
        ))}
      </div>

      <div className="ml-auto flex items-center gap-2 text-[11px] shrink-0">
        {project.trainingRun?.cacheHit && (
          <span className="px-2 py-0.5 bg-indigo-50 text-indigo-700 border border-indigo-200 rounded text-[10px] font-mono">
            cache hit
          </span>
        )}
        {runsCount > 0 && (
          <span className="hidden sm:inline px-2 py-0.5 bg-stone-100 text-stone-600 rounded text-[10px] font-mono">
            {runsCount} run{runsCount > 1 ? "s" : ""}
          </span>
        )}
        {stage.status === "completed" && (
          <span className="px-2 py-0.5 bg-emerald-100 text-emerald-700 rounded text-[10px] font-medium">
            completed
          </span>
        )}
        {onToggleCortex && (
          <button
            onClick={onToggleCortex}
            className={cn(
              "flex items-center gap-1 px-2.5 py-1 rounded border text-[11px] font-medium transition",
              cortexOpen
                ? "bg-stone-900 text-white border-stone-900"
                : "border-stone-300 text-stone-600 hover:bg-stone-100"
            )}
          >
            <Activity className="w-3 h-3" />
            Cortex
          </button>
        )}
      </div>
    </div>
  );
}
