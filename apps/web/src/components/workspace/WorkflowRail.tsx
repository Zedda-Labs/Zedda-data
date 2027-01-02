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
  Pin,
  Settings2,
  ChevronUp,
  ChevronDown,
  GripVertical,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { useEffect, useState, useSyncExternalStore } from "react";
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
  source: "Data sources",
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
  { label: "Data", stages: ["source", "profile", "refine", "compose", "discover"] },
  { label: "Modeling", stages: ["train", "interpret"] },
  { label: "Operations", stages: ["deploy", "monitor", "evolve"] },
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
        : false,
    };
  } catch {
    return defaults;
  }
}

const mobileQuery = "(max-width: 639px)";

function subscribeToMobileWidth(onChange: () => void) {
  const media = window.matchMedia(mobileQuery);
  media.addEventListener("change", onChange);
  return () => media.removeEventListener("change", onChange);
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
  const { order, pinned } = preferences;
  const isMobile = useSyncExternalStore(subscribeToMobileWidth, () => window.matchMedia(mobileQuery).matches, () => false);
  const [mobileExpanded, setMobileExpanded] = useState(false);
  const collapsed = isMobile ? !mobileExpanded : preferences.collapsed;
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
    <>
    {isMobile && mobileExpanded && (
      <button type="button" aria-label="Dismiss workflow sidebar" className="absolute inset-0 z-[9] cursor-default bg-foreground/20" onClick={() => setMobileExpanded(false)} />
    )}
    <aside onKeyDown={event => {
      if (event.key === "Escape" && isMobile && mobileExpanded) setMobileExpanded(false);
    }} className={cn(
      "relative z-10 w-12 shrink-0 border-r border-border bg-sidebar sm:z-auto",
      !collapsed && "sm:w-[232px]",
    )} aria-label="Workflow sidebar">
      <div className={cn(
        "flex h-full flex-col bg-sidebar",
        !collapsed && "absolute inset-y-0 left-0 w-56 border-r border-border shadow-lg sm:static sm:w-full sm:border-0 sm:shadow-none",
      )}>
      <div className={cn("flex shrink-0 items-center justify-between gap-1 border-b border-border p-2", collapsed && "flex-col")}>
        {!collapsed && (
          <span className="text-[13px] font-semibold text-muted-foreground px-1.5">
            Project workflow
          </span>
        )}
        <Button
          type="button"
          variant="ghost"
          size="icon"
          onClick={() => {
            if (isMobile) setMobileExpanded(expanded => !expanded);
            else setPreferences(current => ({ ...current, collapsed: !current.collapsed }));
          }}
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
              <div className="px-3.5 pt-1 pb-0.5 text-[13px] font-medium text-muted-foreground">
                {group.label}
              </div>
            )}
            {stages.map((id) => {
              const stage = project.stages.find(s => s.id === id);
              if (!stage) return null;
              const Icon = STAGE_ICONS[id];
              const isCurrent = project.currentStage === id;
              const isCompleted = stage.status === "completed";

              return (
                <button
                  key={id}
                  onClick={() => {
                    onNavigate(id);
                    if (isMobile) setMobileExpanded(false);
                  }}
                  aria-label={STAGE_TITLES[id]}
                  aria-current={isCurrent ? "step" : undefined}
                  title={collapsed ? STAGE_TITLES[id] : undefined}
                  className={cn(
                    "relative flex w-full items-center min-h-10 gap-2 rounded-md px-2.5 py-1.5 text-sm max-sm:min-h-11",
                    isCurrent ? "bg-accent text-accent-foreground" : "hover:bg-muted",
                    collapsed && "justify-center px-0"
                  )}
                >
                  <div
                    className={cn(
                      "absolute left-0 top-0 bottom-0 w-0.5",
                      isCurrent ? "bg-primary" : "bg-transparent"
                    )}
                  />

                  <div
                    className={cn(
                      "size-6 flex items-center justify-center shrink-0",
                      isCurrent
                        ? "text-primary"
                        : isCompleted
                        ? "text-[#176649]"
                        : "text-muted-foreground"
                    )}
                  >
                    {isCompleted ? (
                      <Check className="size-4" />
                    ) : (
                      <Icon className="size-4" />
                    )}
                  </div>

                  {!collapsed && (
                    <div className="flex-1 text-left min-w-0">
                      <p
                        className={cn(
                          "font-medium truncate leading-tight",
                          isCurrent ? "text-primary" : "text-foreground"
                        )}
                      >
                        {STAGE_TITLES[id]}
                      </p>
                      {isCompleted && <span className="sr-only">Completed</span>}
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
        <div className="border-t border-border p-3 space-y-1.5 text-[13px] text-muted-foreground">
          <div className="flex justify-between">
            <span>Stages</span>
            <span className="tabular-nums font-medium text-foreground">
              {project.stages.filter(s => s.status === "completed").length}/{STAGE_ORDER.length}
            </span>
          </div>
          {project.source && (
            <div className="flex justify-between">
              <span>Dataset</span>
              <span className="tabular-nums font-medium text-foreground truncate ml-2">
                {project.source.rowCount.toLocaleString()} × {project.source.colCount}
              </span>
            </div>
          )}
          <div className="flex justify-between">
            <span>Runs / Endpoints</span>
            <span className="tabular-nums font-medium text-foreground">
              {runsCount} / {activeDepsCount}
            </span>
          </div>
        </div>
      )}
      </div>
    </aside>
    </>
  );
}
