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
  Pin,
  Settings2,
  ChevronUp,
  ChevronDown,
  GripVertical,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { useEffect, useState } from "react";
import { STAGE_ORDER } from "@/lib/store";
import type { Project, StageId } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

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

const STORAGE_KEY = "autosage.workflow-sidebar.v1";

function readPreferences() {
  const defaults = { order: STAGE_ORDER, pinned: [] as StageId[], collapsed: false };
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null");
    const validStages = (value: unknown) => Array.isArray(value)
      ? [...new Set(value.filter((id): id is StageId => STAGE_ORDER.includes(id)))]
      : [];
    const order = validStages(saved?.order);
    return {
      order: [...new Set([...order, ...STAGE_ORDER])],
      pinned: validStages(saved?.pinned),
      collapsed: typeof saved?.collapsed === "boolean"
        ? saved.collapsed
        : window.matchMedia("(max-width: 639px)").matches,
    };
  } catch {
    return defaults;
  }
}

export function WorkflowRail({
  project,
  onNavigate,
}: {
  project: Project;
  onNavigate: (stage: StageId) => void;
}) {
  const [preferences, setPreferences] = useState(readPreferences);
  const [draggedStage, setDraggedStage] = useState<StageId | null>(null);
  const { order, pinned, collapsed } = preferences;
  const defaultOrder = order.every((id, index) => id === STAGE_ORDER[index]);
  const groups = defaultOrder ? STAGE_GROUPS : [{ label: "Pipeline stages", stages: order }];

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(preferences));
    } catch {
      // Sidebar controls remain available when storage is disabled.
    }
  }, [preferences]);

  function moveStage(id: StageId, targetIndex: number) {
    setPreferences(current => {
      const next = current.order.filter(stage => stage !== id);
      next.splice(targetIndex, 0, id);
      return { ...current, order: next };
    });
  }

  const runsCount = project.trainingRuns?.length || (project.trainingRun ? 1 : 0);
  const activeDepsCount = project.deployments.filter(d => d.status === "active").length;

  return (
    <aside className={cn(
      "relative z-10 w-12 shrink-0 border-r border-border bg-card sm:z-auto",
      !collapsed && "sm:w-56 xl:w-60",
    )} aria-label="Workflow sidebar">
      <div className={cn(
        "flex h-full flex-col bg-card",
        !collapsed && "absolute inset-y-0 left-0 w-56 border-r border-border shadow-lg sm:static sm:w-full sm:border-0 sm:shadow-none",
      )}>
      <div className={cn("flex shrink-0 items-center justify-between gap-1 border-b border-border p-2", collapsed && "flex-col")}>
        {!collapsed && (
          <span className="text-[10px] font-semibold text-stone-500 uppercase tracking-wider px-1.5">
            Pipeline Stages
          </span>
        )}
        <Button
          type="button"
          variant="ghost"
          size="icon"
          onClick={() => setPreferences(current => ({ ...current, collapsed: !current.collapsed }))}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-expanded={!collapsed}
          className="size-7 text-muted-foreground"
        >
          {collapsed ? <ChevronRight className="w-3.5 h-3.5" /> : <ChevronLeft className="w-3.5 h-3.5" />}
        </Button>
        <Popover>
          <PopoverTrigger asChild>
            <Button type="button" variant="ghost" size="icon" className="size-7 text-muted-foreground" aria-label="Customize sidebar" title="Customize sidebar">
              <Settings2 />
            </Button>
          </PopoverTrigger>
          <PopoverContent align="start" aria-label="Customize sidebar" className="max-h-[var(--radix-popover-content-available-height)] w-72 max-w-[calc(100vw-1rem)] overflow-y-auto p-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold">Customize sidebar</h2>
              <Button type="button" variant="ghost" size="sm" onClick={() => setPreferences(current => ({ ...current, order: STAGE_ORDER, pinned: [] }))}>
                Reset
              </Button>
            </div>
            <ol className="divide-y divide-border">
              {order.map((id, index) => (
                <li key={id} className={cn("flex items-center gap-1 py-1", draggedStage === id && "opacity-50")}
                  onDragOver={event => event.preventDefault()}
                  onDrop={event => {
                    event.preventDefault();
                    if (draggedStage && draggedStage !== id) moveStage(draggedStage, index);
                    setDraggedStage(null);
                  }}
                >
                  <span draggable onDragStart={event => {
                    event.dataTransfer.setData("text/plain", id);
                    event.dataTransfer.effectAllowed = "move";
                    setDraggedStage(id);
                  }} onDragEnd={() => setDraggedStage(null)} className="cursor-grab p-1 text-muted-foreground" aria-hidden="true">
                    <GripVertical className="size-4" />
                  </span>
                  <span className="flex-1 text-sm">{STAGE_TITLES[id]}</span>
                  <Button type="button" variant={pinned.includes(id) ? "secondary" : "ghost"} size="icon" className="size-7"
                    aria-label={`Pin ${STAGE_TITLES[id]}`} aria-pressed={pinned.includes(id)}
                    onClick={() => setPreferences(current => ({
                      ...current,
                      pinned: current.pinned.includes(id) ? current.pinned.filter(stage => stage !== id) : [...current.pinned, id],
                    }))}
                  ><Pin /></Button>
                  <Button type="button" variant="ghost" size="icon" className="size-7" aria-label={`Move ${STAGE_TITLES[id]} up`} disabled={index === 0} onClick={() => moveStage(id, index - 1)}><ChevronUp /></Button>
                  <Button type="button" variant="ghost" size="icon" className="size-7" aria-label={`Move ${STAGE_TITLES[id]} down`} disabled={index === order.length - 1} onClick={() => moveStage(id, index + 1)}><ChevronDown /></Button>
                </li>
              ))}
            </ol>
          </PopoverContent>
        </Popover>
      </div>

      <nav aria-label="Pipeline stages" className="flex-1 space-y-3 overflow-y-auto px-1.5 py-2">
        {[{ label: "Pinned", stages: order.filter(id => pinned.includes(id)) }, ...groups].map((group) => {
          const stages = group.label === "Pinned" ? group.stages : group.stages.filter(id => !pinned.includes(id));
          if (!stages.length) return null;
          return (
          <div key={group.label} role="group" aria-label={group.label} className="space-y-0.5">
            {!collapsed && (
              <div className="px-3.5 pt-1 pb-0.5 text-[10px] font-medium uppercase tracking-wider text-stone-400">
                {group.label}
              </div>
            )}
            {stages.map((id) => {
              const stage = project.stages.find(s => s.id === id);
              if (!stage) return null;
              const Icon = STAGE_ICONS[id];
              const isCurrent = project.currentStage === id;
              const isCompleted = stage.status === "completed";
              const isActive = stage.status === "active";

              return (
                <button
                  key={id}
                  onClick={() => {
                    onNavigate(id);
                    if (!collapsed && window.matchMedia("(max-width: 639px)").matches) {
                      setPreferences(current => ({ ...current, collapsed: true }));
                    }
                  }}
                  aria-label={STAGE_TITLES[id]}
                  aria-current={isCurrent ? "step" : undefined}
                  title={collapsed ? STAGE_TITLES[id] : undefined}
                  className={cn(
                    "relative flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-xs",
                    isCurrent ? "bg-accent text-accent-foreground" : "hover:bg-muted",
                    collapsed && "justify-center px-0"
                  )}
                >
                  <div
                    className={cn(
                      "absolute left-0 top-0 bottom-0 w-0.5",
                      isCurrent ? "bg-primary" : isCompleted ? "bg-emerald-400" : "bg-transparent"
                    )}
                  />

                  <div
                    className={cn(
                      "w-6 h-6 rounded flex items-center justify-center shrink-0",
                      isCurrent
                        ? "bg-primary text-primary-foreground"
                        : isCompleted
                        ? "bg-emerald-100 text-emerald-700"
                        : "bg-stone-100 text-stone-400"
                    )}
                  >
                    {isCompleted ? (
                      <Check className="w-3 h-3" />
                    ) : isActive ? (
                      <Loader2 className="w-3 h-3 motion-safe:animate-spin" />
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
          );
        })}
      </nav>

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
    </aside>
  );
}
