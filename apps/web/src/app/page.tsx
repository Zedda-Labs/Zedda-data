"use client";

import { useEffect, useState, useSyncExternalStore } from "react";
import { useAutoSage, STAGE_NAMES } from "@/lib/store";
import type { Project } from "@/lib/types";
import { WorkflowRail } from "@/components/workspace/WorkflowRail";
import { Cortex } from "@/components/workspace/Cortex";
import { CortexChat } from "@/components/workspace/CortexChat";
import { StageHeader } from "@/components/workspace/StageHeader";
import { SourceStage } from "@/components/workspace/stages/SourceStage";
import { ProfileStage } from "@/components/workspace/stages/ProfileStage";
import { RefineStage } from "@/components/workspace/stages/RefineStage";
import { ComposeStage } from "@/components/workspace/stages/ComposeStage";
import { DiscoverStage } from "@/components/workspace/stages/DiscoverStage";
import { TrainStage } from "@/components/workspace/stages/TrainStage";
import { InterpretStage } from "@/components/workspace/stages/InterpretStage";
import { DeployStage } from "@/components/workspace/stages/DeployStage";
import { MonitorStage } from "@/components/workspace/stages/MonitorStage";
import { EvolveStage } from "@/components/workspace/stages/EvolveStage";
import { SystemLogPanel } from "@/components/workspace/SystemLogPanel";
import { HomeDashboard } from "@/components/workspace/HomeDashboard";
import { AuthBillingModal } from "@/components/workspace/AuthBillingModal";
import { LLMOpsPanel } from "@/components/workspace/LLMOpsPanel";
import { CommandCenter } from "@/components/workspace/CommandCenter";
import * as api from "@/lib/api";
import type { ProjectLineage } from "@/lib/types";
import {
  Database,
  Sparkles,
  ChevronRight,
  LayoutDashboard,
  Terminal,
  MessageSquare,
  ShieldCheck,
  Building2,
  Search,
  GitBranch,
  Layers2,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

type WorkspaceTab = "home" | "mlops" | "llm";

const subscribeNoop = () => () => {};

export default function Home() {
  const mounted = useSyncExternalStore(subscribeNoop, () => true, () => false);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("home");
  const [studioMode, setStudioMode] = useState<"stage" | "lineage">("stage");
  const [cmdOpen, setCmdOpen] = useState(false);
  const [cortexOpen, setCortexOpen] = useState(true);
  const [chatOpen, setChatOpen] = useState(false);
  const [logsOpen, setLogsOpen] = useState(false);
  const [railCollapsed, setRailCollapsed] = useState(false);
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
    selectProject,
    navigateStage,
    refreshInsights,
    user,
    org,
    planTier,
  } = useAutoSage();

  useEffect(() => {
    bootstrap();
  }, [bootstrap]);

  // Retry backend connection every 3s until connected
  useEffect(() => {
    if (backendReady) return;
    let attempts = 0;
    const timer = setInterval(async () => {
      attempts++;
      await checkBackend();
      if (attempts >= 20) clearInterval(timer);
    }, 3000);
    return () => clearInterval(timer);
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
    setActiveTab("mlops");
  };

  if (!mounted || !bootstrapped) {
    return (
      <div className="h-screen w-screen flex items-center justify-center bg-white">
        <div className="flex items-center gap-2 text-sm text-stone-500">
          <Sparkles className="w-5 h-5 animate-spin text-stone-900" />
          <span>Initializing AutoSage Data…</span>
        </div>
      </div>
    );
  }

  return (
    <div className="h-screen w-screen overflow-hidden bg-white text-stone-900 flex flex-col relative">
      {/* Top bar */}
      <header className="h-13 bi-ribbon flex items-center px-4 gap-3 shrink-0 z-20">
        {/* Logo */}
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-md bg-gradient-to-br from-slate-900 to-indigo-700 flex items-center justify-center shadow-sm">
            <Sparkles className="w-4 h-4 text-white" />
          </div>
          <span className="font-semibold text-sm tracking-tight text-slate-900">AutoSage Data</span>
        </div>

        {/* Workspace Nav Tabs */}
        <nav className="flex items-center gap-1">
          <button
            onClick={() => setActiveTab("home")}
            className={cn(
              "flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition",
              activeTab === "home"
                ? "bg-stone-900 text-white shadow-sm"
                : "text-stone-600 hover:bg-stone-100 hover:text-stone-900"
            )}
          >
            <LayoutDashboard className="w-3.5 h-3.5" />
            Home
          </button>

          <button
            onClick={handleOpenMlOps}
            className={cn(
              "flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition",
              activeTab === "mlops"
                ? "bg-stone-900 text-white shadow-sm"
                : "text-stone-600 hover:bg-stone-100 hover:text-stone-900"
            )}
          >
            <Database className="w-3.5 h-3.5" />
            Data Intelligence & MLOps
          </button>

          <button
            onClick={() => setActiveTab("llm")}
            className={cn(
              "flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition",
              activeTab === "llm"
                ? "bg-indigo-700 text-white shadow-sm"
                : "text-stone-600 hover:bg-stone-100 hover:text-stone-900"
            )}
          >
            <Sparkles className="w-3.5 h-3.5" />
            AI & LLM Ops
          </button>
        </nav>

        {/* Project switcher (only in MLOps tab) */}
        {activeTab === "mlops" && projects.length > 0 && (
          <>
            <div className="h-5 w-px bg-stone-200 mx-1" />
            <ProjectSwitcher
              projects={projects}
              currentId={currentProjectId}
              onSelect={selectProject}
              onNew={() => createProject(`Dataset Project ${projects.length + 1}`)}
            />
          </>
        )}

        {/* Right utilities */}
        <div className="ml-auto flex items-center gap-2">
          <Button
            size="sm"
            variant="outline"
            onClick={() => setCmdOpen(true)}
            className="text-xs gap-1.5 h-8 text-stone-600"
            title="Open Command Palette (Ctrl+K)"
          >
            <Search className="w-3.5 h-3.5" />
            <span className="hidden md:inline">Search</span>
            <kbd className="text-[10px] font-mono px-1 py-0.2 bg-stone-100 border border-stone-200 rounded">
              ⌘K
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
                <Building2 className="w-3.5 h-3.5 text-indigo-600" />
                <span className="max-w-[120px] truncate">{org?.name || user.email}</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-50 text-indigo-700 font-mono uppercase">{planTier}</span>
              </>
            ) : (
              <>
                <ShieldCheck className="w-3.5 h-3.5 text-indigo-600" />
                <span>Sign In / Org</span>
              </>
            )}
          </Button>
          <Badge
            variant="outline"
            className={cn(
              "text-[10px] font-mono",
              backendReady
                ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                : "border-amber-200 bg-amber-50 text-amber-700"
            )}
          >
            {backendReady ? "Core Engine Online" : "Core Engine Offline"}
          </Badge>

          {activeTab === "mlops" && currentProject && (
            <>
              <Button
                size="sm"
                variant="outline"
                onClick={() => setLogsOpen(v => !v)}
                className="text-xs gap-1.5 h-8"
              >
                <Terminal className="w-3.5 h-3.5" />
                Logs
              </Button>
              <Button
                size="sm"
                variant={chatOpen ? "default" : "outline"}
                onClick={() => setChatOpen(v => !v)}
                className="text-xs gap-1.5 h-8"
              >
                <MessageSquare className="w-3.5 h-3.5" />
                Cortex Chat
              </Button>
            </>
          )}
        </div>
      </header>

      {/* Main Workspace Body */}
      <div className="flex-1 flex overflow-hidden">
        {activeTab === "llm" ? (
          <div className="flex-1 overflow-y-auto w-full h-full bg-stone-50/50">
            <LLMOpsPanel />
          </div>
        ) : activeTab === "home" ? (
          <div className="flex-1 overflow-y-auto w-full h-full bg-stone-50/50">
            <HomeDashboard
              projects={projects}
              onNewDataset={async () => {
                const pid = await createProject(`Dataset Project ${projects.length + 1}`);
                selectProject(pid);
                setStudioMode("stage");
                setActiveTab("mlops");
              }}
              onOpenProject={(pid) => {
                selectProject(pid);
                setStudioMode("stage");
                setActiveTab("mlops");
              }}
              onOpenProjectDag={(pid) => {
                selectProject(pid);
                setStudioMode("lineage");
                setActiveTab("mlops");
              }}
              onOpenMlOps={handleOpenMlOps}
              onOpenLlmOps={() => setActiveTab("llm")}
              onOpenCommandPalette={() => setCmdOpen(true)}
            />
          </div>
        ) : currentProject ? (
          <>
            {/* Left Stage Rail (MLOps) */}
            <div
              className={cn(
                "border-r border-stone-200 bg-white transition-all duration-200 shrink-0",
                railCollapsed ? "w-12" : "w-56"
              )}
            >
              <WorkflowRail
                project={currentProject}
                collapsed={railCollapsed}
                onToggleCollapse={() => setRailCollapsed(!railCollapsed)}
                onNavigate={(stage) => {
                  setStudioMode("stage");
                  navigateStage(stage);
                }}
              />
            </div>

            {/* Center Stage View */}
            <main className="flex-1 flex flex-col min-w-0 bi-canvas overflow-hidden">
              <StageHeader
                project={currentProject}
                studioMode={studioMode}
                onChangeStudioMode={setStudioMode}
                cortexOpen={cortexOpen}
                onToggleCortex={() => setCortexOpen(!cortexOpen)}
              />

              <div className="flex-1 overflow-y-auto p-5 md:p-6 max-w-7xl w-full mx-auto">
                {studioMode === "lineage" ? (
                  <LineageSummaryBridge
                    project={currentProject}
                    onSwitchToStages={() => setStudioMode("stage")}
                  />
                ) : (
                  <StageContent project={currentProject} />
                )}
              </div>
            </main>

            {/* Right Cortex AI Panel */}
            {cortexOpen && (
              <div className="w-80 border-l border-stone-200 bg-white shrink-0 overflow-y-auto">
                <Cortex project={currentProject} />
              </div>
            )}
          </>
        ) : null}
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
  onNew,
}: {
  projects: Project[];
  currentId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
}) {
  const [open, setOpen] = useState(false);
  const current = projects.find(p => p.id === currentId);

  return (
    <div className="relative">
      <button
        onClick={() => setOpen(!open)}
        className="flex items-center gap-1 text-xs font-medium text-stone-700 bg-stone-100 hover:bg-stone-200 px-2.5 py-1 rounded transition max-w-xs truncate"
      >
        <span className="truncate">{current?.name || "Select Project"}</span>
        <ChevronRight className={cn("w-3 h-3 transition-transform shrink-0", open && "rotate-90")} />
      </button>

      {open && (
        <div className="absolute top-full left-0 mt-1 w-64 bg-white border border-stone-200 rounded-md shadow-lg py-1 z-30">
          <div className="px-3 py-1 text-[10px] uppercase font-mono text-stone-400 border-b border-stone-100">
            Active Projects
          </div>
          <div className="max-h-48 overflow-y-auto py-1">
            {projects.map((p) => (
              <button
                key={p.id}
                onClick={() => {
                  onSelect(p.id);
                  setOpen(false);
                }}
                className={cn(
                  "w-full text-left px-3 py-1.5 text-xs hover:bg-stone-100 transition truncate flex items-center justify-between",
                  p.id === currentId && "bg-stone-50 text-stone-900 font-semibold"
                )}
              >
                <span className="truncate">{p.name}</span>
                <span className="text-[10px] text-stone-400 font-mono ml-2">
                  {STAGE_NAMES[p.currentStage]}
                </span>
              </button>
            ))}
          </div>
          <div className="border-t border-stone-100 pt-1 px-1">
            <button
              onClick={() => {
                onNew();
                setOpen(false);
              }}
              className="w-full text-left px-2 py-1.5 text-xs text-stone-600 hover:bg-stone-100 rounded transition flex items-center gap-1.5 font-medium"
            >
              <span>+ New Project</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function StageContent({ project }: { project: Project }) {
  switch (project.currentStage) {
    case "source":
      return <SourceStage />;
    case "profile":
      return <ProfileStage />;
    case "refine":
      return <RefineStage />;
    case "compose":
      return <ComposeStage />;
    case "discover":
      return <DiscoverStage />;
    case "train":
      return <TrainStage />;
    case "interpret":
      return <InterpretStage />;
    case "deploy":
      return <DeployStage />;
    case "monitor":
      return <MonitorStage />;
    case "evolve":
      return <EvolveStage />;
    default:
      return null;
  }
}

function LineageSummaryBridge({
  project,
  onSwitchToStages,
}: {
  project: Project;
  onSwitchToStages: () => void;
}) {
  const fetchKey = `${project.id}:${project.updatedAt}`;
  const [state, setState] = useState<{ key: string; data: ProjectLineage | null }>({ key: "", data: null });
  const loading = state.key !== fetchKey;
  const lineage = state.key === fetchKey ? state.data : null;

  useEffect(() => {
    let active = true;
    api
      .fetchProjectLineage(project.id)
      .then((res) => {
        if (active) setState({ key: fetchKey, data: res });
      })
      .catch(() => {
        if (active) setState({ key: fetchKey, data: null });
      });
    return () => {
      active = false;
    };
  }, [project.id, fetchKey]);

  return (
    <div className="bi-card p-6 space-y-4">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-base font-semibold text-stone-900 flex items-center gap-2">
            <GitBranch className="w-4 h-4 text-indigo-600" />
            Live Project Lineage — {project.name}
          </h2>
          <p className="text-xs text-stone-500 mt-0.5">
            Real persisted artifact graph from Core Engine (`GET /api/v1/projects/{project.id.slice(0, 8)}.../lineage`)
          </p>
        </div>
        <button
          onClick={onSwitchToStages}
          className="text-xs px-3 py-1.5 rounded bg-stone-900 text-white hover:bg-stone-800 flex items-center gap-1.5"
        >
          <Layers2 className="w-3.5 h-3.5" />
          Back to Lifecycle Studio
        </button>
      </div>

      {loading ? (
        <p className="text-xs text-stone-400 py-4">Loading live lineage graph…</p>
      ) : !lineage || lineage.nodes.length === 0 ? (
        <div className="border border-dashed border-stone-200 rounded-lg p-6 text-center text-xs text-stone-500">
          Upload a dataset or run an SDK `@pipeline` to populate lineage nodes.
        </div>
      ) : (
        <div className="space-y-4">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="border border-stone-200 rounded-lg p-3 bg-stone-50">
              <p className="text-[10px] uppercase text-stone-500">Nodes</p>
              <p className="text-xl font-bold font-mono text-stone-900">{lineage.summary.totalNodes ?? lineage.nodes.length}</p>
            </div>
            <div className="border border-stone-200 rounded-lg p-3 bg-stone-50">
              <p className="text-[10px] uppercase text-stone-500">Edges</p>
              <p className="text-xl font-bold font-mono text-indigo-700">{lineage.summary.totalEdges ?? lineage.edges.length}</p>
            </div>
            <div className="border border-stone-200 rounded-lg p-3 bg-stone-50">
              <p className="text-[10px] uppercase text-stone-500">Training Runs</p>
              <p className="text-xl font-bold font-mono text-stone-900">{lineage.summary.trainingRuns ?? 0}</p>
            </div>
            <div className="border border-stone-200 rounded-lg p-3 bg-stone-50">
              <p className="text-[10px] uppercase text-stone-500">SDK Pipelines</p>
              <p className="text-xl font-bold font-mono text-emerald-700">{lineage.summary.pipelineRuns ?? 0}</p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
            {lineage.nodes.slice(0, 12).map((n) => (
              <div key={n.id} className="border border-stone-200 rounded-md px-3 py-2 bg-white flex items-center justify-between text-xs">
                <div className="min-w-0">
                  <p className="font-medium text-stone-900 truncate">{n.label}</p>
                  <p className="text-[10px] font-mono text-stone-400">{n.nodeType}</p>
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-stone-100 text-stone-700 shrink-0">
                  {n.status}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
