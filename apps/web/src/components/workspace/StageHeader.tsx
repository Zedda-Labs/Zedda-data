"use client";

import { useAutoSage, STAGE_NAMES, STAGE_ORDER } from "@/lib/store";
import type { Project, StageId } from "@/lib/types";
import { ChevronRight, Activity } from "lucide-react";
import { cn } from "@/lib/utils";

interface StageHeaderProps {
  project: Project;
  cortexOpen?: boolean;
  onToggleCortex?: () => void;
}

export function StageHeader({ project, cortexOpen, onToggleCortex }: StageHeaderProps) {
  const { navigateStage } = useAutoSage();
  const stage = project.stages.find(s => s.id === project.currentStage);
  if (!stage) return null;

  const idx = STAGE_ORDER.indexOf(project.currentStage);

  return (
    <div className="border-b border-stone-200 bg-white px-6 py-3 flex items-center gap-4">
      <div className="flex items-center gap-1 text-[11px] text-stone-400 overflow-x-auto">
        {STAGE_ORDER.slice(0, idx + 1).map((s, i) => (
          <div key={s} className="flex items-center gap-1 shrink-0">
            {i > 0 && <ChevronRight className="w-3 h-3" />}
            <button
              onClick={() => navigateStage(s as StageId)}
              className={
                i === idx
                  ? "text-stone-900 font-medium"
                  : "hover:text-stone-700"
              }
            >
              {STAGE_NAMES[s]}
            </button>
          </div>
        ))}
      </div>

      <div className="ml-auto flex items-center gap-3 text-[11px] shrink-0">
        <span className="text-stone-400 hidden md:inline">{stage.description}</span>
        {stage.status === "completed" && (
          <span className="px-2 py-0.5 bg-emerald-100 text-emerald-700 rounded text-[10px] font-medium">
            completed
          </span>
        )}
        {onToggleCortex && (
          <button
            onClick={onToggleCortex}
            className={cn(
              "flex items-center gap-1 px-2 py-1 rounded border text-[11px] transition",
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
