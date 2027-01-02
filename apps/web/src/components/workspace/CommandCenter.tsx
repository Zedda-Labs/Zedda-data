"use client";

import { useEffect } from "react";
import {
  Activity,
  BarChart3,
  Brain,
  Database,
  FolderKanban,
  GitBranch,
  GitCompareArrows,
  Layers,
  LayoutDashboard,
  MessageSquare,
  Plus,
  RefreshCw,
  Rocket,
  ScanLine,
  ShieldCheck,
  Cpu,
  Terminal,
  Upload,
  Wand2,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import {
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
  CommandSeparator,
  CommandShortcut,
} from "@/components/ui/command";
import { STAGE_NAMES, STAGE_ORDER, useAutoSage } from "@/lib/store";
import type { Project, StageId } from "@/lib/types";
import { toast } from "sonner";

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

interface CommandCenterProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  activeTab: "home" | "mlops" | "llm";
  studioMode: "stage" | "lineage";
  currentProject?: Project;
  onSelectTab: (tab: "home" | "mlops" | "llm") => void;
  onSelectStudioMode: (mode: "stage" | "lineage") => void;
  onOpenAuthModal: () => void;
  onToggleLogs: () => void;
  onToggleChat: () => void;
  onToggleCortex: () => void;
}

export function CommandCenter({
  open,
  onOpenChange,
  currentProject,
  onSelectTab,
  onSelectStudioMode,
  onOpenAuthModal,
  onToggleLogs,
  onToggleChat,
  onToggleCortex,
}: CommandCenterProps) {
  const {
    projects,
    currentProjectId,
    selectProject,
    createProject,
    navigateStage,
    runProfile,
    autoClean,
    runDriftCheck,
  } = useAutoSage();

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        onOpenChange(!open);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onOpenChange]);

  const closeAnd = (fn: () => void | Promise<void>) => {
    onOpenChange(false);
    void Promise.resolve()
      .then(fn)
      .catch((e: any) => toast.error(e?.message || "Command failed"));
  };

  const activeDeployment = currentProject?.deployments.find(d => d.status === "active");

  return (
    <CommandDialog
      open={open}
      onOpenChange={onOpenChange}
      title="AutoSage Data Command Palette"
      description="Jump between workspaces, pipeline stages, projects, and live MLOps actions"
      className="sm:max-w-xl"
    >
      <CommandInput placeholder="Type a command, stage, or project name…" />
      <CommandList className="max-h-[380px]">
        <CommandEmpty>No matching workspace command or project.</CommandEmpty>

        <CommandGroup heading="Workspace Views">
          <CommandItem
            onSelect={() => closeAnd(() => onSelectTab("home"))}
            value="home launchpad overview dashboard"
          >
            <LayoutDashboard className="w-4 h-4 text-muted-foreground" />
            <span>Home Launchpad</span>
            <CommandShortcut>Home</CommandShortcut>
          </CommandItem>
          <CommandItem
            onSelect={() =>
              closeAnd(() => {
                onSelectTab("mlops");
                onSelectStudioMode("stage");
              })
            }
            value="mlops lifecycle studio stages"
          >
            <Database className="w-4 h-4 text-muted-foreground" />
            <span>Lifecycle Studio</span>
            <CommandShortcut>Stages</CommandShortcut>
          </CommandItem>
          <CommandItem
            onSelect={() =>
              closeAnd(() => {
                onSelectTab("mlops");
                onSelectStudioMode("lineage");
              })
            }
            value="lineage dag canvas pipeline graph zenml"
          >
            <GitBranch className="w-4 h-4 text-primary" />
            <span>Live Lineage DAG Canvas</span>
            <CommandShortcut>DAG</CommandShortcut>
          </CommandItem>
          <CommandItem
            onSelect={() => closeAnd(() => onSelectTab("llm"))}
            value="ai llm ops gateway security evals cost"
          >
            <Cpu className="w-4 h-4 text-primary" />
            <span>AI & LLM Ops Console</span>
            <CommandShortcut>LLM</CommandShortcut>
          </CommandItem>
        </CommandGroup>

        {currentProject && (
          <>
            <CommandSeparator />
            <CommandGroup heading={`Stages — ${currentProject.name}`}>
              {STAGE_ORDER.map((stageId) => {
                const Icon = STAGE_ICONS[stageId];
                const stageMeta = currentProject.stages.find(s => s.id === stageId);
                return (
                  <CommandItem
                    key={stageId}
                    value={`stage ${stageId} ${STAGE_NAMES[stageId]}`}
                    onSelect={() =>
                      closeAnd(() => {
                        onSelectTab("mlops");
                        onSelectStudioMode("stage");
                        navigateStage(stageId);
                      })
                    }
                  >
                    <Icon className="w-4 h-4 text-muted-foreground" />
                    <span>Go to {STAGE_NAMES[stageId]}</span>
                    <CommandShortcut>{stageMeta?.status || "pending"}</CommandShortcut>
                  </CommandItem>
                );
              })}
            </CommandGroup>
          </>
        )}

        <CommandSeparator />
        <CommandGroup heading="Quick Actions">
          <CommandItem
            value="create new dataset project"
            onSelect={() =>
              closeAnd(async () => {
                const pid = await createProject(`Dataset Project ${projects.length + 1}`);
                selectProject(pid);
                onSelectTab("mlops");
                onSelectStudioMode("stage");
              })
            }
          >
            <Plus className="w-4 h-4 text-emerald-600" />
            <span>Create New Dataset Project</span>
          </CommandItem>

          {currentProject?.source && currentProject.source.modality !== "vision" && (
            <>
              <CommandItem
                value="run profile dataset duckdb"
                onSelect={() =>
                  closeAnd(async () => {
                    onSelectTab("mlops");
                    onSelectStudioMode("stage");
                    navigateStage("profile");
                    await runProfile({ force: true, stayOnStage: true });
                  })
                }
              >
                <ScanLine className="w-4 h-4 text-primary" />
                <span>Run Dataset Profile</span>
              </CommandItem>
              {currentProject.profile && (
                <CommandItem
                  value="auto clean dataset refine"
                  onSelect={() =>
                    closeAnd(async () => {
                      onSelectTab("mlops");
                      onSelectStudioMode("stage");
                      navigateStage("refine");
                      await autoClean();
                    })
                  }
                >
                  <Wand2 className="w-4 h-4 text-amber-600" />
                  <span>Auto-Clean Active Dataset</span>
                </CommandItem>
              )}
            </>
          )}

          {activeDeployment && (
            <CommandItem
              value="run drift check psi monitor"
              onSelect={() =>
                closeAnd(async () => {
                  onSelectTab("mlops");
                  onSelectStudioMode("stage");
                  navigateStage("monitor");
                  await runDriftCheck(activeDeployment.id);
                })
              }
            >
              <Activity className="w-4 h-4 text-rose-600" />
              <span>Run Production PSI Drift Check</span>
            </CommandItem>
          )}

          <CommandItem value="toggle cortex insights drawer" onSelect={() => closeAnd(onToggleCortex)}>
            <Activity className="w-4 h-4 text-muted-foreground" />
            <span>Toggle Cortex Insights Panel</span>
          </CommandItem>
          <CommandItem value="toggle cortex chat assistant" onSelect={() => closeAnd(onToggleChat)}>
            <MessageSquare className="w-4 h-4 text-muted-foreground" />
            <span>Toggle Cortex AI Chat</span>
          </CommandItem>
          <CommandItem value="toggle system execution logs" onSelect={() => closeAnd(onToggleLogs)}>
            <Terminal className="w-4 h-4 text-muted-foreground" />
            <span>Toggle Execution Logs</span>
          </CommandItem>
          <CommandItem value="auth account organization billing plans" onSelect={() => closeAnd(onOpenAuthModal)}>
            <ShieldCheck className="w-4 h-4 text-primary" />
            <span>Open Account, Org & Billing</span>
          </CommandItem>
        </CommandGroup>

        {projects.length > 0 && (
          <>
            <CommandSeparator />
            <CommandGroup heading="Switch Project">
              {projects.map((p) => (
                <CommandItem
                  key={p.id}
                  value={`project ${p.name} ${p.source?.name || ""}`}
                  onSelect={() =>
                    closeAnd(() => {
                      selectProject(p.id);
                      onSelectTab("mlops");
                    })
                  }
                >
                  <FolderKanban className="w-4 h-4 text-muted-foreground" />
                  <span className="truncate">{p.name}</span>
                  <CommandShortcut>
                    {p.id === currentProjectId ? "active" : STAGE_NAMES[p.currentStage]}
                  </CommandShortcut>
                </CommandItem>
              ))}
            </CommandGroup>
          </>
        )}
      </CommandList>
      <div className="flex items-center justify-between border-t border-border bg-muted/60 px-3 py-2 text-[11px] text-muted-foreground">
        <div className="flex items-center gap-3">
          <span><kbd className="rounded border border-border bg-card px-1 py-0.5 font-mono text-[10px] text-foreground">↑↓</kbd> Navigate</span>
          <span><kbd className="rounded border border-border bg-card px-1 py-0.5 font-mono text-[10px] text-foreground">↵</kbd> Select</span>
          <span><kbd className="rounded border border-border bg-card px-1 py-0.5 font-mono text-[10px] text-foreground">Esc</kbd> Close</span>
        </div>
        <span><kbd className="rounded border border-border bg-card px-1 py-0.5 font-mono text-[10px] text-foreground">Ctrl / ⌘ K</kbd> Toggle</span>
      </div>
    </CommandDialog>
  );
}
