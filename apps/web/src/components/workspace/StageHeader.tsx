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
  const navigateStage = useAutoSage(state => state.navigateStage);
  const stage = project.stages.find(s => s.id === project.currentStage);
  if (!stage) return null;

  const idx = STAGE_ORDER.indexOf(project.currentStage);
  const runsCount = project.trainingRuns?.length || (project.trainingRun ? 1 : 0);

  return (
    <div className="bi-ribbon flex shrink-0 flex-wrap items-center gap-x-2 gap-y-1.5 px-3 py-2 md:gap-3 md:px-5">
      {onChangeStudioMode && (
        <div className="inline-flex items-center rounded-md border border-stone-200 bg-stone-50 p-0.5 text-[11px] shrink-0">
          <button
            onClick={() => onChangeStudioMode("stage")}
            aria-label="Lifecycle Studio"
            aria-pressed={studioMode === "stage"}
            className={cn(
              "flex min-h-8 items-center gap-1 rounded px-2 font-medium transition md:min-h-6 md:px-2.5",
              studioMode === "stage"
                ? "bg-accent text-accent-foreground shadow-xs"
                : "text-stone-500 hover:text-stone-800"
            )}
          >
            <Layers2 className="w-3 h-3" />
            <span className="md:hidden">Studio</span>
            <span className="hidden md:inline">Lifecycle Studio</span>
          </button>
          <button
            onClick={() => onChangeStudioMode("lineage")}
            aria-label="Lineage DAG"
            aria-pressed={studioMode === "lineage"}
            className={cn(
              "flex min-h-8 items-center gap-1 rounded px-2 font-medium transition md:min-h-6 md:px-2.5",
              studioMode === "lineage"
                ? "bg-accent text-accent-foreground shadow-xs"
                : "text-stone-500 hover:text-stone-800"
            )}
          >
            <GitBranch className="w-3 h-3" />
            <span className="md:hidden">Lineage</span>
            <span className="hidden md:inline">Lineage DAG</span>
          </button>
        </div>
      )}

      <div className="order-last flex w-full items-center gap-2 text-xs font-medium text-foreground md:hidden">
        <span aria-current={studioMode === "stage" ? "step" : undefined}>
          {studioMode === "stage" ? STAGE_NAMES[project.currentStage] : "Lineage DAG"}
        </span>
        {studioMode === "stage" && stage.status === "completed" && (
          <span className="rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] text-emerald-800">Completed</span>
        )}
      </div>
      <nav aria-label="Stage history" className="hidden min-w-0 items-center gap-1 overflow-x-auto text-[11px] text-muted-foreground md:flex">
        {STAGE_ORDER.slice(0, idx + 1).map((s, i) => (
          <div key={s} className="flex items-center gap-1 shrink-0">
            {i > 0 && <ChevronRight className="w-3 h-3" />}
            <button
              aria-current={i === idx && studioMode === "stage" ? "step" : undefined}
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
      </nav>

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
          <span className="hidden rounded bg-emerald-100 px-2 py-0.5 text-[10px] font-medium text-emerald-800 md:inline">
            completed
          </span>
        )}
        {onToggleCortex && (
          <button
            onClick={onToggleCortex}
            aria-pressed={Boolean(cortexOpen)}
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
