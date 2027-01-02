"use client";

import { useEffect, useState, useSyncExternalStore } from "react";
import dynamic from "next/dynamic";
import { useShallow } from "zustand/react/shallow";
import { useAutoSage, STAGE_NAMES } from "@/lib/store";
import type { Project } from "@/lib/types";
import { WorkflowRail } from "@/components/workspace/WorkflowRail";
import { StageHeader } from "@/components/workspace/StageHeader";
import { SourceStage } from "@/components/workspace/stages/SourceStage";
import { DiscoverStage } from "@/components/workspace/stages/DiscoverStage";
import { HomeDashboard } from "@/components/workspace/HomeDashboard";
import { CommandCenter } from "@/components/workspace/CommandCenter";
import {
  Database,
  Cpu,
  ChevronRight,
  LayoutDashboard,
  Terminal,
  MessageSquare,
  ShieldCheck,
  Building2,
  Search,
  Pencil,
  Trash2,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import { toast } from "sonner";

const Cortex = dynamic(() => import("@/components/workspace/Cortex").then(module => module.Cortex), { loading: WorkspaceLoading });
const CortexChat = dynamic(() => import("@/components/workspace/CortexChat").then(module => module.CortexChat), { loading: PanelLoading });
const ProfileStage = dynamic(() => import("@/components/workspace/stages/ProfileStage").then(module => module.ProfileStage), { loading: WorkspaceLoading });
const RefineStage = dynamic(() => import("@/components/workspace/stages/RefineStage").then(module => module.RefineStage), { loading: WorkspaceLoading });
const ComposeStage = dynamic(() => import("@/components/workspace/stages/ComposeStage").then(module => module.ComposeStage), { loading: WorkspaceLoading });
const TrainStage = dynamic(() => import("@/components/workspace/stages/TrainStage").then(module => module.TrainStage), { loading: WorkspaceLoading });
const InterpretStage = dynamic(() => import("@/components/workspace/stages/InterpretStage").then(module => module.InterpretStage), { loading: WorkspaceLoading });
const DeployStage = dynamic(() => import("@/components/workspace/stages/DeployStage").then(module => module.DeployStage), { loading: WorkspaceLoading });
const MonitorStage = dynamic(() => import("@/components/workspace/stages/MonitorStage").then(module => module.MonitorStage), { loading: WorkspaceLoading });
const EvolveStage = dynamic(() => import("@/components/workspace/stages/EvolveStage").then(module => module.EvolveStage), { loading: WorkspaceLoading });
const SystemLogPanel = dynamic(() => import("@/components/workspace/SystemLogPanel").then(module => module.SystemLogPanel), { loading: PanelLoading });
const AuthBillingModal = dynamic(() => import("@/components/workspace/AuthBillingModal").then(module => module.AuthBillingModal), { loading: PanelLoading });
const LLMOpsPanel = dynamic(() => import("@/components/workspace/LLMOpsPanel").then(module => module.LLMOpsPanel), { loading: WorkspaceLoading });
const LineageCanvas = dynamic(() => import("@/components/workspace/LineageCanvas").then(module => module.LineageCanvas), { loading: WorkspaceLoading });

function WorkspaceLoading() {
  return (
    <div className="bi-card space-y-4 p-4 sm:p-5">
      <p role="status" className="text-sm text-muted-foreground">Loading workspace view…</p>
      <div aria-hidden="true" className="space-y-3">
        <div className="h-6 w-40 rounded bg-muted" />
        <div className="h-52 rounded bg-muted/60" />
      </div>
    </div>
  );
}

function PanelLoading() {
  return (
    <p role="status" className="fixed bottom-4 right-4 z-50 rounded-md border bg-card px-4 py-2 text-sm shadow-sm">
      Opening panel…
    </p>
  );
}

type WorkspaceTab = "home" | "mlops" | "llm";

const subscribeNoop = () => () => {};

export default function Home() {
  const mounted = useSyncExternalStore(subscribeNoop, () => true, () => false);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("home");
  const [studioMode, setStudioMode] = useState<"stage" | "lineage">("stage");
  const [cmdOpen, setCmdOpen] = useState(false);
  const [cortexOpen, setCortexOpen] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [logsOpen, setLogsOpen] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authModalTab, setAuthModalTab] = useState<"account" | "orgs" | "billing">("account");

  const {
    bootstrapped,
    backendReady,
    checkBackend,
    bootstrap,
    projects,
    currentProjectId,
    createProject,
    deleteProject,
    renameProject,
    selectProject,
    navigateStage,
    refreshInsights,
    user,
    org,
    planTier,
  } = useAutoSage(useShallow(state => ({
    bootstrapped: state.bootstrapped,
    backendReady: state.backendReady,
    checkBackend: state.checkBackend,
    bootstrap: state.bootstrap,
    projects: state.projects,
    currentProjectId: state.currentProjectId,
    createProject: state.createProject,
    deleteProject: state.deleteProject,
    renameProject: state.renameProject,
    selectProject: state.selectProject,
    navigateStage: state.navigateStage,
    refreshInsights: state.refreshInsights,
    user: state.user,
    org: state.org,
    planTier: state.planTier,
  })));

  useEffect(() => {
    bootstrap();
  }, [bootstrap]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    let active = true;
    const modal = new URLSearchParams(window.location.search).get("modal");
    if (modal === "billing" || modal === "orgs" || modal === "account") {
      queueMicrotask(() => {
        if (!active) return;
        setAuthModalTab(modal);
        setAuthModalOpen(true);
      });
    }
    const handleOpenBilling = () => {
      setAuthModalTab("billing");
      setAuthModalOpen(true);
    };
    const handleAuthExpired = () => {
      useAutoSage.getState().handleSessionExpired();
      setAuthModalTab("account");
      setAuthModalOpen(true);
    };
    window.addEventListener("autosage:open-billing", handleOpenBilling);
    window.addEventListener("autosage:auth-expired", handleAuthExpired);
    return () => {
      active = false;
      window.removeEventListener("autosage:open-billing", handleOpenBilling);
      window.removeEventListener("autosage:auth-expired", handleAuthExpired);
    };
  }, []);

  // Retry backend connection every 3s until connected
  useEffect(() => {
    if (backendReady) return;
    let cancelled = false;
    let attempts = 0;
    const timer = setInterval(async () => {
      if (cancelled) return;
      attempts++;
      try {
        await checkBackend();
      } catch {
        // handled inside checkBackend
      }
      if (!cancelled && attempts >= 20) clearInterval(timer);
    }, 3000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [backendReady, checkBackend]);

  const currentProject = projects.find(p => p.id === currentProjectId) || projects[0];
  const hasCurrentProject = Boolean(currentProject);
  const currentProjectStage = currentProject?.currentStage;
  const currentProjectUpdatedAt = currentProject?.updatedAt;

  // Refresh insights when project or stage changes
  useEffect(() => {
    if (hasCurrentProject) {
      refreshInsights();
    }
  }, [hasCurrentProject, currentProjectId, currentProjectStage, currentProjectUpdatedAt, refreshInsights]);

  const handleOpenMlOps = async () => {
    let pid = currentProjectId;
    if (!pid || projects.length === 0) {
      pid = await createProject("ML Pipeline Project");
    }
    if (pid) selectProject(pid);
    setStudioMode("stage");
    setActiveTab("mlops");
  };

  if (!mounted || !bootstrapped) {
    return (
      <div className="min-h-dvh bg-background">
        <div className="bi-ribbon flex h-14 items-center gap-2 px-4">
          <Database aria-hidden="true" className="size-4 text-primary" />
          <span className="text-sm font-semibold">AutoSage Data</span>
        </div>
        <main aria-busy="true" className="mx-auto max-w-7xl space-y-5 p-5 md:p-8">
          <p role="status" className="text-sm text-muted-foreground">Loading workspace…</p>
          <div className="grid gap-4 sm:grid-cols-3">
            <Skeleton className="h-24" />
            <Skeleton className="h-24" />
            <Skeleton className="h-24" />
          </div>
          <Skeleton className="h-52" />
        </main>
      </div>
    );
  }

  return (
    <div className="relative flex h-dvh w-full flex-col overflow-hidden bg-background text-foreground">
      <a href="#workspace-content" className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-2 focus:z-50 focus:rounded-md focus:bg-card focus:px-3 focus:py-2 focus:text-sm focus:shadow-md">
        Skip to workspace
      </a>
      {/* Top bar */}
      <header className="bi-ribbon relative z-20 flex min-h-14 shrink-0 flex-wrap items-center gap-x-3 gap-y-1.5 px-3 py-2 sm:px-4">
        {/* Logo */}
        <div className="flex items-center gap-2">
          <div className="flex size-7 items-center justify-center rounded-md border border-primary/20 bg-accent">
            <Database aria-hidden="true" className="size-4 text-primary" />
          </div>
          <span className="whitespace-nowrap text-base font-semibold tracking-tight">AutoSage Data</span>
        </div>

        {/* Workspace Nav Tabs */}
        <nav aria-label="Workspace" className="order-last flex w-full flex-wrap items-center gap-1 sm:order-none sm:w-auto">
          <button
            onClick={() => setActiveTab("home")}
            aria-current={activeTab === "home" ? "page" : undefined}
            className={cn(
              "flex min-h-9 items-center gap-1.5 rounded-md px-2.5 text-sm font-medium transition sm:px-3",
              activeTab === "home"
                ? "bg-accent text-accent-foreground"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            )}
          >
            <LayoutDashboard className="w-3.5 h-3.5" />
            Overview
          </button>

          <button
            onClick={handleOpenMlOps}
            aria-label="Data Intelligence & MLOps"
            aria-current={activeTab === "mlops" ? "page" : undefined}
            className={cn(
              "flex min-h-9 items-center gap-1.5 rounded-md px-2.5 text-sm font-medium transition sm:px-3",
              activeTab === "mlops"
                ? "bg-accent text-accent-foreground"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            )}
          >
            <Database className="w-3.5 h-3.5" />
            Data Studio
          </button>

          <button
            onClick={() => setActiveTab("llm")}
            aria-label="AI & LLM Ops"
            aria-current={activeTab === "llm" ? "page" : undefined}
            className={cn(
              "flex min-h-9 items-center gap-1.5 rounded-md px-2.5 text-sm font-medium transition sm:px-3",
              activeTab === "llm"
                ? "bg-accent text-accent-foreground"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            )}
          >
            <Cpu className="w-3.5 h-3.5" />
            LLM Ops
          </button>
        </nav>

        {/* Project switcher (only in MLOps tab) */}
        {activeTab === "mlops" && projects.length > 0 && (
          <>
            <div aria-hidden="true" className="mx-1 hidden h-5 w-px bg-border sm:block" />
            <ProjectSwitcher
              projects={projects}
              currentId={currentProjectId}
              onSelect={selectProject}
              onRename={renameProject}
              onDelete={deleteProject}
              onNew={() => createProject(`Dataset Project ${projects.length + 1}`)}
            />
          </>
        )}

        {/* Right utilities */}
        <div className="flex max-w-full flex-wrap items-center gap-1.5 sm:ml-auto sm:gap-2">
          <Button
            size="sm"
            variant="outline"
            onClick={() => setCmdOpen(true)}
            className="text-xs gap-1.5 h-8 text-muted-foreground"
            title="Open Command Palette (Ctrl+K)"
            aria-label="Open Command Palette"
          >
            <Search className="w-3.5 h-3.5" />
            <span className="hidden md:inline">Search</span>
            <kbd className="hidden rounded border border-border bg-muted px-1 py-0.2 font-mono text-[13px] sm:inline">
              Ctrl / ⌘ K
            </kbd>
          </Button>
          <Button
            size="sm"
            variant="outline"
            onClick={() => { setAuthModalTab(user ? "orgs" : "account"); setAuthModalOpen(true); }}
            className="text-xs gap-1.5 h-8"
          >
            {user ? (
              <>
                <Building2 className="w-3.5 h-3.5 text-primary" />
                <span className="max-w-[120px] truncate">{org?.name || user.email}</span>
                <span className="text-[13px] px-1.5 py-0.5 rounded bg-accent text-primary font-mono uppercase">{planTier}</span>
              </>
            ) : (
              <>
                <ShieldCheck className="w-3.5 h-3.5 text-primary" />
                <span>Sign In / Org</span>
              </>
            )}
          </Button>
          {backendReady ? (
            <Badge
              variant="outline"
              role="status"
              className="text-[13px] font-mono border-emerald-200 bg-emerald-50 text-emerald-700"
            >
              <span className="whitespace-nowrap"><span className="sr-only sm:not-sr-only">Core Engine </span>Online</span>
            </Badge>
          ) : (
            <button
              type="button"
              onClick={() => void checkBackend().then(() => {
                if (useAutoSage.getState().backendReady) toast.success("Core Engine connected");
                else toast.error("Core Engine is still unreachable");
              })}
              title="Retry Core Engine connection"
              className="inline-flex items-center gap-1 rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 text-[13px] font-mono text-amber-700 hover:bg-amber-100"
            >
              <span className="sr-only sm:not-sr-only">Core Engine </span>Offline · Retry
            </button>
          )}

          {activeTab === "mlops" && currentProject && (
            <>
              <Button
                size="sm"
                variant="outline"
                onClick={() => setLogsOpen(v => !v)}
                aria-label="Logs"
                title="Logs"
                className="text-xs gap-1.5 h-8"
              >
                <Terminal className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Logs</span>
              </Button>
              <Button
                size="sm"
                variant={chatOpen ? "default" : "outline"}
                onClick={() => setChatOpen(v => !v)}
                aria-label="Cortex Chat"
                title="Cortex Chat"
                className="text-xs gap-1.5 h-8"
              >
                <MessageSquare className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Cortex Chat</span>
              </Button>
            </>
          )}
        </div>
      </header>

      {/* Main Workspace Body */}
      <div className="relative flex min-h-0 flex-1 overflow-hidden">
        {activeTab === "llm" ? (
          <main id="workspace-content" tabIndex={-1} className="h-full w-full flex-1 overflow-y-auto bg-background">
            <LLMOpsPanel />
          </main>
        ) : activeTab === "home" ? (
          <div className="flex-1 overflow-y-auto w-full h-full bg-background">
            <HomeDashboard
              projects={projects}
              backendReady={backendReady}
              onNewDataset={async () => {
                const pid = await createProject(`Dataset Project ${projects.length + 1}`);
                selectProject(pid);
                setStudioMode("stage");
                setActiveTab("mlops");
              }}
              onOpenProject={(pid, stage) => {
                selectProject(pid);
                if (stage) navigateStage(stage);
                setStudioMode("stage");
                setActiveTab("mlops");
              }}
              onOpenProjectDag={(pid) => {
                selectProject(pid);
                setStudioMode("lineage");
                setActiveTab("mlops");
              }}
              onRenameProject={renameProject}
              onDeleteProject={deleteProject}
              onOpenMlOps={handleOpenMlOps}
              onOpenLlmOps={() => setActiveTab("llm")}
              onOpenCommandPalette={() => setCmdOpen(true)}
            />
          </div>
        ) : currentProject ? (
          <>
            <WorkflowRail
              project={currentProject}
              onNavigate={(stage) => {
                setStudioMode("stage");
                navigateStage(stage);
              }}
            />

            {/* Center Stage View */}
            <main id="workspace-content" tabIndex={-1} className="flex min-w-0 flex-1 flex-col overflow-hidden bi-canvas">
              <StageHeader
                project={currentProject}
                studioMode={studioMode}
                onChangeStudioMode={setStudioMode}
                cortexOpen={cortexOpen}
                onToggleCortex={() => setCortexOpen(!cortexOpen)}
              />

              <div className="min-h-0 w-full flex-1 overflow-auto p-3 sm:p-5 xl:p-8">
                {studioMode === "lineage" ? (
                  <LineageCanvas
                    project={currentProject}
                    onSwitchToStages={(targetStage) => {
                      setStudioMode("stage");
                      if (targetStage) navigateStage(targetStage);
                    }}
                  />
                ) : (
                  <StageContent project={currentProject} />
                )}
              </div>
            </main>

            {/* Right Cortex AI Panel */}
            {cortexOpen && (
              <aside aria-label="Cortex insights" className="absolute inset-y-0 right-0 z-10 flex w-80 max-w-[calc(100%-3rem)] shrink-0 flex-col overflow-hidden border-l border-border bg-card shadow-lg xl:static xl:max-w-none xl:shadow-none">
                <div className="flex shrink-0 justify-end border-b border-border px-2 py-1 xl:hidden">
                  <Button variant="ghost" size="sm" onClick={() => setCortexOpen(false)}>Close Cortex</Button>
                </div>
                <div className="min-h-0 flex-1">
                  <Cortex project={currentProject} />
                </div>
              </aside>
            )}
          </>
        ) : (
          <main id="workspace-content" tabIndex={-1} className="w-full overflow-y-auto p-4 sm:p-6">
            <div className="bi-card mx-auto max-w-lg space-y-3 p-5">
              <h1 className="font-semibold">Open a project</h1>
              <p className="text-sm text-muted-foreground">Create a project to start with a file, database, or sample dataset.</p>
              <Button onClick={() => setActiveTab("home")}>Go to workspace overview</Button>
            </div>
          </main>
        )}
      </div>

      {/* Slide-over System Logs Panel */}
      {logsOpen && <SystemLogPanel onClose={() => setLogsOpen(false)} />}

      {/* Cortex Chat Panel */}
      {chatOpen && <CortexChat onClose={() => setChatOpen(false)} />}

      {/* Auth / Org / SaaS Billing Modal */}
      {authModalOpen && (
        <AuthBillingModal initialTab={authModalTab} onClose={() => setAuthModalOpen(false)} />
      )}

      {/* Global Ctrl+K Command Palette */}
      <CommandCenter
        open={cmdOpen}
        onOpenChange={setCmdOpen}
        activeTab={activeTab}
        studioMode={studioMode}
        currentProject={currentProject}
        onSelectTab={setActiveTab}
        onSelectStudioMode={setStudioMode}
        onOpenAuthModal={() => {
          setAuthModalTab(user ? "orgs" : "account");
          setAuthModalOpen(true);
        }}
        onToggleLogs={() => setLogsOpen(v => !v)}
        onToggleChat={() => setChatOpen(v => !v)}
        onToggleCortex={() => setCortexOpen(v => !v)}
      />
    </div>
  );
}

function ProjectSwitcher({
  projects,
  currentId,
  onSelect,
  onRename,
  onDelete,
  onNew,
}: {
  projects: Project[];
  currentId: string | null;
  onSelect: (id: string) => void;
  onRename: (id: string, name: string) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
  onNew: () => Promise<string>;
}) {
  const [open, setOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState("");
  const current = projects.find(p => p.id === currentId);

  return (
    <Popover open={open} onOpenChange={(next) => { setOpen(next); if (!next) setEditingId(null); }}>
      <PopoverTrigger asChild>
        <button type="button"
          aria-label={current ? `Switch project, current project ${current.name}` : "Select Project"}
          className="flex h-8 min-w-0 max-w-[9.5rem] items-center gap-1 rounded-md bg-muted px-2.5 text-xs font-medium text-foreground hover:bg-accent sm:max-w-52"
        >
          <span className="truncate">{current?.name || "Select Project"}</span>
          <ChevronRight aria-hidden="true" className={cn("size-3 shrink-0 motion-safe:transition-transform", open && "rotate-90")} />
        </button>
      </PopoverTrigger>
      <PopoverContent aria-label="Active projects" align="start" collisionPadding={12} className="w-72 max-w-[calc(100vw-1.5rem)] p-1 motion-reduce:animate-none!">
          <div className="border-b px-2.5 py-2 text-xs font-medium text-muted-foreground">
            Active Projects
          </div>
          <div className="max-h-[min(14rem,45dvh)] overflow-y-auto py-1">
            {projects.map((p) => (
              <div
                key={p.id}
                className={cn(
                  "flex min-h-9 w-full items-center gap-1 rounded px-2 py-1 text-xs hover:bg-muted",
                  p.id === currentId && "bg-accent font-semibold text-accent-foreground"
                )}
              >
                {editingId === p.id ? (
                  <form
                    className="flex flex-1 items-center gap-1"
                    onSubmit={async (e) => {
                      e.preventDefault();
                      const trimmed = draftName.trim();
                      if (!trimmed) return;
                      await onRename(p.id, trimmed);
                      toast.success(`Renamed project to "${trimmed}"`);
                      setEditingId(null);
                    }}
                  >
                    <input
                      aria-label={`Rename ${p.name}`}
                      value={draftName}
                      onChange={e => setDraftName(e.target.value)}
                      autoFocus
                      className="h-6 flex-1 min-w-0 rounded border border-input bg-background px-1.5 text-xs font-normal"
                    />
                    <button type="submit" className="px-1.5 py-0.5 text-[11px] font-medium text-primary hover:underline">Save</button>
                  </form>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => {
                        onSelect(p.id);
                        setOpen(false);
                      }}
                      className="flex flex-1 min-w-0 items-center justify-between gap-2 text-left py-0.5"
                      aria-current={p.id === currentId ? "true" : undefined}
                    >
                      <span className="truncate">{p.name}</span>
                      <span className="shrink-0 text-[11px] text-muted-foreground">
                        {STAGE_NAMES[p.currentStage]}
                      </span>
                    </button>
                    <button
                      type="button"
                      aria-label={`Rename ${p.name}`}
                      title="Rename project"
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingId(p.id);
                        setDraftName(p.name);
                      }}
                      className="p-1 text-muted-foreground hover:text-foreground rounded"
                    >
                      <Pencil className="size-3" />
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete ${p.name}`}
                      title="Delete project"
                      onClick={(e) => {
                        e.stopPropagation();
                        if (window.confirm(`Delete "${p.name}"?`)) {
                          void onDelete(p.id).then(() => toast.success(`Deleted "${p.name}"`));
                        }
                      }}
                      className="p-1 text-muted-foreground hover:text-destructive rounded"
                    >
                      <Trash2 className="size-3" />
                    </button>
                  </>
                )}
              </div>
            ))}
          </div>
          <div className="border-t pt-1">
            <button
              onClick={() => {
                setOpen(false);
                void onNew().catch(error => toast.error(error instanceof Error ? error.message : "Could not create the project."));
              }}
              className="flex min-h-9 w-full items-center rounded px-2.5 text-left text-xs font-medium hover:bg-muted"
            >
              <span>+ New Project</span>
            </button>
          </div>
      </PopoverContent>
    </Popover>
  );
}

function StageContent({ project }: { project: Project }) {
  switch (project.currentStage) {
    case "source":
      return <SourceStage key={project.id} />;
    case "profile":
      return <ProfileStage key={project.id} />;
    case "refine":
      return <RefineStage key={project.id} />;
    case "compose":
      return <ComposeStage key={project.id} />;
    case "discover":
      return <DiscoverStage key={project.id} />;
    case "train":
      return <TrainStage key={project.id} />;
    case "interpret":
      return <InterpretStage key={project.id} />;
    case "deploy":
      return <DeployStage key={project.id} />;
    case "monitor":
      return <MonitorStage key={project.id} />;
    case "evolve":
      return <EvolveStage key={project.id} />;
    default:
      return null;
  }
}
