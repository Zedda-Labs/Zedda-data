"use client";

import {
  Upload,
  ScanLine,
  Wand2,
  Layers,
  BarChart3,
  Brain,
  GitCompareArrows,
  Rocket,
  Activity,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  Check,
  Loader2,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { STAGE_ORDER } from "@/lib/store";
import type { Project, StageId } from "@/lib/types";
import { cn } from "@/lib/utils";

const STAGE_ICONS: Record<StageId, LucideIcon> = {
  source: Upload,
  profile: ScanLine,
  refine: Wand2,
  compose: Layers,
  discover: BarChart3,
  train: Brain,
  interpret: GitCompareArrows,
  deploy: Rocket,
  monitor: Activity,
  evolve: RefreshCw,
};

const STAGE_TITLES: Record<StageId, string> = {
  source: "Source",
  profile: "Profile",
  refine: "Refine",
  compose: "Compose",
  discover: "Discover",
  train: "Train",
  interpret: "Interpret",
  deploy: "Deploy",
  monitor: "Monitor",
  evolve: "Evolve",
};

const STAGE_GROUPS: Array<{ label: string; stages: StageId[] }> = [
  { label: "Data Prep", stages: ["source", "profile", "refine", "compose", "discover"] },
  { label: "Model & DL", stages: ["train", "interpret"] },
  { label: "Serve & Govern", stages: ["deploy", "monitor", "evolve"] },
];

export function WorkflowRail({
  project,
  collapsed,
  onToggleCollapse,
  onNavigate,
}: {
  project: Project;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onNavigate: (stage: StageId) => void;
}) {
  const runsCount = project.trainingRuns?.length || (project.trainingRun ? 1 : 0);
  const activeDepsCount = project.deployments.filter(d => d.status === "active").length;

  return (
    <div className="h-full flex flex-col">
      <div className="h-10 border-b border-stone-200 flex items-center justify-between px-2.5">
        {!collapsed && (
          <span className="text-[10px] font-semibold text-stone-500 uppercase tracking-wider px-1.5">
            Pipeline Stages
          </span>
        )}
        <button
          onClick={onToggleCollapse}
          title={collapsed ? "Expand workflow rail" : "Collapse workflow rail"}
          className="p-1.5 hover:bg-stone-100 rounded text-stone-500"
        >
          {collapsed ? <ChevronRight className="w-3.5 h-3.5" /> : <ChevronLeft className="w-3.5 h-3.5" />}
        </button>
      </div>

      <div className="flex-1 overflow-y-auto py-2 space-y-3">
        {STAGE_GROUPS.map((group) => (
          <div key={group.label} className="space-y-0.5">
            {!collapsed && (
              <div className="px-3.5 pt-1 pb-0.5 text-[10px] font-medium uppercase tracking-wider text-stone-400">
                {group.label}
              </div>
            )}
            {group.stages.map((id) => {
              const stage = project.stages.find(s => s.id === id);
              if (!stage) return null;
              const Icon = STAGE_ICONS[id];
              const isCurrent = project.currentStage === id;
              const isCompleted = stage.status === "completed";
              const isActive = stage.status === "active";

              return (
                <button
                  key={id}
                  onClick={() => onNavigate(id)}
                  title={collapsed ? STAGE_TITLES[id] : undefined}
                  className={cn(
                    "w-full flex items-center gap-2 px-3 py-1.5 text-xs transition group relative",
                    isCurrent ? "bg-stone-100" : "hover:bg-stone-50",
                    collapsed && "justify-center px-1.5"
                  )}
                >
                  <div
                    className={cn(
                      "absolute left-0 top-0 bottom-0 w-0.5",
                      isCurrent ? "bg-stone-900" : isCompleted ? "bg-emerald-400" : "bg-transparent"
                    )}
                  />

                  <div
                    className={cn(
                      "w-6 h-6 rounded flex items-center justify-center shrink-0",
                      isCurrent
                        ? "bg-stone-900 text-white"
                        : isCompleted
                        ? "bg-emerald-100 text-emerald-700"
                        : "bg-stone-100 text-stone-400"
                    )}
                  >
                    {isCompleted ? (
                      <Check className="w-3 h-3" />
                    ) : isActive ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <Icon className="w-3 h-3" />
                    )}
                  </div>

                  {!collapsed && (
                    <div className="flex-1 text-left min-w-0">
                      <p
                        className={cn(
                          "font-medium truncate leading-tight",
                          isCurrent ? "text-stone-900" : isCompleted ? "text-stone-700" : "text-stone-500"
                        )}
                      >
                        {STAGE_TITLES[id]}
                      </p>
                      {(isCurrent || isCompleted) && (
                        <p className="text-[10px] text-stone-400 truncate">
                          {isCompleted ? "done" : "active"}
                        </p>
                      )}
                    </div>
                  )}
                </button>
              );
            })}
          </div>
        ))}
      </div>

      {!collapsed && (
        <div className="border-t border-stone-200 p-3 space-y-1.5 text-[10px] text-stone-500 bg-stone-50/60">
          <div className="flex justify-between">
            <span>Stages</span>
            <span className="font-mono font-semibold text-stone-700">
              {project.stages.filter(s => s.status === "completed").length}/{STAGE_ORDER.length}
            </span>
          </div>
          {project.source && (
            <div className="flex justify-between">
              <span>Dataset</span>
              <span className="font-mono font-semibold text-stone-700 truncate ml-2">
                {project.source.rowCount.toLocaleString()} × {project.source.colCount}
              </span>
            </div>
          )}
          <div className="flex justify-between">
            <span>Runs / Endpoints</span>
            <span className="font-mono font-semibold text-stone-700">
              {runsCount} / {activeDepsCount}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
