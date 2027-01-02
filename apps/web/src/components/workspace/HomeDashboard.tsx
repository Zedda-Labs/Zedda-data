"use client";

import { useEffect, useState } from "react";
import {
  Activity, ArrowRight, Bell, Brain, Cpu, Database, FolderOpen, GitBranch,
  Layers, MoreHorizontal, Pencil, Rocket, Search, Trash2, Upload,
} from "lucide-react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { listTrainingRuns, type TrainingRunSummary } from "@/lib/api";
import { STAGE_NAMES } from "@/lib/store";
import type { Project, StageId } from "@/lib/types";

interface HomeDashboardProps {
  projects: Project[];
  backendReady: boolean;
  onNewDataset: () => Promise<void>;
  onOpenProject: (projectId: string, stage?: StageId) => void;
  onOpenProjectDag: (projectId: string) => void;
  onRenameProject?: (projectId: string, name: string) => Promise<void>;
  onDeleteProject?: (projectId: string) => Promise<void>;
  onOpenMlOps: () => void;
  onOpenLlmOps: () => void;
  onOpenCommandPalette: () => void;
}

function projectRuns(project: Project) {
  return project.trainingRuns?.length ? project.trainingRuns : project.trainingRun ? [project.trainingRun] : [];
}

function projectAlerts(project: Project) {
  // Use monitor reports for drift so Cortex's summary does not duplicate an alert.
  const pending = project.insights.filter(insight =>
    insight.status === "pending" && insight.severity !== "info" && insight.type !== "drift_alert"
  );
  const alerts = pending.map(insight => ({
    id: insight.id,
    title: insight.title,
    severity: insight.severity,
    date: insight.createdAt,
    stage: insight.stage === "global" ? project.currentStage : insight.stage,
  }));
  const latestByEndpoint = new Map<string, Project["driftReports"][number]>();
  for (const report of project.driftReports) {
    const previous = latestByEndpoint.get(report.deploymentId);
    if (!previous || previous.generatedAt < report.generatedAt) latestByEndpoint.set(report.deploymentId, report);
  }
  for (const report of latestByEndpoint.values()) {
    if (!report.driftDetected) continue;
    alerts.push({
      id: report.id,
      title: "Model drift detected",
      severity: report.retrainingRecommended || report.predictionDrift?.driftLevel === "high" ? "critical" : "warning",
      date: report.generatedAt,
      stage: "monitor",
    });
  }
  return alerts.map(alert => ({ ...alert, project }));
}

const dateFormat = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" });

export function HomeDashboard({
  projects, backendReady, onNewDataset, onOpenProject, onOpenProjectDag,
  onRenameProject, onDeleteProject,
  onOpenMlOps, onOpenLlmOps, onOpenCommandPalette,
}: HomeDashboardProps) {
  const [showAll, setShowAll] = useState(false);
  const [creating, setCreating] = useState(false);
  const [renameTarget, setRenameTarget] = useState<Project | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<Project | null>(null);
  const [mutating, setMutating] = useState(false);
  const scope = JSON.stringify(projects.filter(project => !project.isLocalOnly).map(project => project.id).sort());
  const [jobSnapshot, setJobSnapshot] = useState<{
    scope: string;
    runs: Map<string, TrainingRunSummary[]>;
  }>();

  useEffect(() => {
    const ids = JSON.parse(scope) as string[];
    if (!backendReady || !ids.length) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      const results = await Promise.allSettled(ids.map(id => listTrainingRuns(id, controller.signal)));
      if (controller.signal.aborted) return;
      const runs = new Map<string, TrainingRunSummary[]>();
      results.forEach((result, index) => {
        if (result.status === "fulfilled") runs.set(ids[index], result.value);
      });
      setJobSnapshot({ scope, runs });
      timer = setTimeout(refresh, 10_000);
    }
    void refresh();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [backendReady, scope]);

  const liveRuns = backendReady && jobSnapshot?.scope === scope ? jobSnapshot.runs : undefined;
  const syncedCount = projects.filter(project => !project.isLocalOnly).length;
  const checkingJobs = backendReady && syncedCount > 0 && !liveRuns;
  const partialJobs = syncedCount > 0 && (!backendReady || (liveRuns && liveRuns.size < syncedCount));
  const jobs = projects.flatMap(project =>
    (liveRuns?.get(project.id) ?? []).filter(run => run.status === "queued" || run.status === "running" || run.status === "failed")
      .map(run => ({ ...run, project }))
  ).sort((a, b) => Number(b.status === "failed") - Number(a.status === "failed") || Date.parse(b.startedAt) - Date.parse(a.startedAt));
  const alerts = projects.flatMap(projectAlerts).sort((a, b) =>
    Number(b.severity === "critical") - Number(a.severity === "critical") || b.date - a.date
  );
  const recent = [...projects].sort((a, b) => b.updatedAt - a.updatedAt);
  const metrics = [
    { label: "Projects", value: projects.length, icon: FolderOpen },
    { label: "Datasets", value: projects.reduce((sum, p) => sum + new Set([
      ...(p.datasets ?? []).map(dataset => dataset.id), ...(p.source ? [p.source.id] : []),
    ]).size, 0), icon: Database },
    { label: "Experiment runs", value: projects.reduce((sum, p) =>
      sum + (liveRuns?.get(p.id)?.length ?? projectRuns(p).length), 0), icon: Brain },
    { label: "Active endpoints", value: projects.reduce((sum, p) =>
      sum + p.deployments.filter(deployment => deployment.status === "active").length, 0), icon: Rocket },
    { label: "Served predictions", value: projects.reduce((sum, p) =>
      sum + p.deployments.reduce((count, d) => count + (d.predictionCount || 0), 0), 0), icon: Activity },
    { label: "Registered versions", value: projects.reduce((sum, p) =>
      sum + (p.registeredModels ?? []).reduce((count, m) => count + m.versions.length, 0), 0), icon: Layers },
  ];

  async function createProject() {
    if (creating) return;
    setCreating(true);
    try {
      await onNewDataset();
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Could not create the project.");
    } finally {
      setCreating(false);
    }
  }

  return (
    <main id="workspace-content" tabIndex={-1} className="mx-auto w-full max-w-[1440px] space-y-6 px-4 py-7 sm:px-6 lg:px-8">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="workspace-title">Workspace overview</h1>
          <p className="mt-1 text-sm text-muted-foreground">AutoSage Data workbench — resume projects, track training runs, and review alerts.</p>
        </div>
        <Button onClick={createProject} disabled={creating}><Upload />{creating ? "Creating project…" : "New dataset project"}</Button>
      </header>

      {projects.length > 0 && (
        <section aria-label="Workspace statistics" className="bi-card overflow-hidden">
          <dl className="grid grid-cols-2 divide-y divide-border sm:grid-cols-3 sm:divide-x xl:grid-cols-6 xl:divide-y-0">
            {metrics.map(({ label, value, icon: Icon }) => (
              <div className="min-w-0 px-4 py-3.5" key={label}>
                <dt className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                  <Icon aria-hidden="true" className="size-3.5 shrink-0 text-primary" />{label}
                </dt>
                <dd className="mt-1.5 font-mono text-xl font-semibold tabular-nums text-foreground sm:text-2xl">{value.toLocaleString()}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}

      <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        <section aria-labelledby="recent-projects-heading" className="bi-card min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-muted px-4 py-3">
            <h2 id="recent-projects-heading" className="workspace-heading">{showAll ? "All projects" : "Recent projects"}</h2>
            {recent.length > 5 && (
              <Button size="sm" variant="ghost" onClick={() => setShowAll(value => !value)}>
                {showAll ? "Show recent" : `View all ${recent.length}`}
              </Button>
            )}
          </div>
          {recent.length === 0 ? (
            <div className="space-y-3 px-5 py-10 text-center">
              <FolderOpen aria-hidden="true" className="mx-auto size-7 text-primary" />
              <h3 className="font-medium">No projects yet</h3>
              <p className="text-sm text-muted-foreground">Create a project to upload a file, connect a database or try a sample dataset.</p>
              <Button size="sm" variant="outline" onClick={createProject} disabled={creating}>Create first project</Button>
            </div>
          ) : (
            <ul className="divide-y">
              {(showAll ? recent : recent.slice(0, 5)).map(project => {
                const runs = projectRuns(project);
                const best = runs[0]?.models.find(model => model.isBest) ?? runs[0]?.models[0];
                const completed = project.stages.filter(stage => stage.status === "completed").length;
                const endpoints = project.deployments.filter(deployment => deployment.status === "active").length;
                return (
                  <li key={project.id} className="grid gap-3 p-4 hover:bg-muted/60 sm:grid-cols-[minmax(0,1fr)_auto]">
                    <div className="min-w-0 space-y-1.5">
                      <div className="flex items-center gap-2">
                        <button type="button" onClick={() => onOpenProject(project.id)} className="block max-w-full truncate rounded text-left text-sm font-semibold hover:text-primary">
                          {project.name}
                        </button>
                        {project.source?.modality && (
                          <span className="shrink-0 rounded border border-border bg-muted px-1.5 py-0.5 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
                            {project.source.modality}
                          </span>
                        )}
                        {typeof project.profile?.qualityScore === "number" && (
                          <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
                            {project.profile.qualityScore}% quality
                          </span>
                        )}
                      </div>
                      <p className="truncate text-[13px] text-muted-foreground">
                        {project.source
                          ? `${project.source.name} · ${project.source.rowCount.toLocaleString()} rows × ${project.source.colCount} columns`
                          : "No dataset attached"}
                      </p>
                      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[13px] text-muted-foreground">
                        <Badge variant="secondary">{STAGE_NAMES[project.currentStage]} · {completed}/{project.stages.length}</Badge>
                        <span className="tabular-nums">{liveRuns?.get(project.id)?.length ?? runs.length} runs</span>
                        {endpoints > 0 && <span className="tabular-nums">{endpoints} live API{endpoints === 1 ? "" : "s"}</span>}
                        {best && Number.isFinite(best.testScore) && <span className="font-mono tabular-nums">{best.algorithm} · {best.testScore.toFixed(3)}</span>}
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 sm:flex-col sm:items-end">
                      <time dateTime={new Date(project.updatedAt).toISOString()} className="mr-1 text-[13px] tabular-nums text-muted-foreground sm:mr-0">
                        {dateFormat.format(project.updatedAt)}
                      </time>
                      <div className="flex items-center gap-1">
                        <Button size="sm" variant="outline" className="h-7 px-2.5 text-xs" onClick={() => onOpenProject(project.id)}>
                          Open
                        </Button>
                        <DropdownMenu>
                          <DropdownMenuTrigger asChild>
                            <Button
                              size="icon"
                              variant="ghost"
                              className="size-7 text-muted-foreground hover:text-foreground"
                              aria-label={`Project actions for ${project.name}`}
                            >
                              <MoreHorizontal className="size-4" />
                            </Button>
                          </DropdownMenuTrigger>
                          <DropdownMenuContent align="end" className="w-44">
                            <DropdownMenuItem onClick={() => onOpenProjectDag(project.id)}>
                              <GitBranch className="size-3.5" /> View Lineage DAG
                            </DropdownMenuItem>
                            {onRenameProject && (
                              <DropdownMenuItem onClick={() => { setRenameTarget(project); setRenameValue(project.name); }}>
                                <Pencil className="size-3.5" /> Rename project
                              </DropdownMenuItem>
                            )}
                            {onDeleteProject && (
                              <>
                                <DropdownMenuSeparator />
                                <DropdownMenuItem variant="destructive" onClick={() => setDeleteTarget(project)}>
                                  <Trash2 className="size-3.5" /> Delete project
                                </DropdownMenuItem>
                              </>
                            )}
                          </DropdownMenuContent>
                        </DropdownMenu>
                      </div>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        <div className="min-w-0 space-y-5">
          <section aria-labelledby="alerts-heading" className="bi-card">
            <div className="flex items-center justify-between gap-2 border-b bg-muted px-4 py-3">
              <h2 id="alerts-heading" className="flex items-center gap-2 font-semibold"><Bell aria-hidden="true" className="size-4 text-primary" />Alerts</h2>
              <Badge variant="secondary">{alerts.length}</Badge>
            </div>
            {alerts.length === 0 ? (
              <p className="px-4 py-5 text-sm text-muted-foreground">No project alerts to review.</p>
            ) : (
              <ul className="max-h-80 divide-y overflow-auto">
                {alerts.map(alert => (
                  <li key={`${alert.project.id}:${alert.id}`}>
                    <button type="button" onClick={() => onOpenProject(alert.project.id, alert.stage)} className="flex w-full items-center gap-3 px-4 py-3 text-left hover:bg-muted/60">
                      <span className="min-w-0 flex-1">
                        <span className="block break-words text-sm font-medium">{alert.title}</span>
                        <span className="block truncate text-[13px] text-muted-foreground">{alert.project.name}</span>
                      </span>
                      <Badge variant={alert.severity === "critical" ? "destructive" : "secondary"}>{alert.severity === "critical" ? "Critical" : "Warning"}</Badge>
                      <ArrowRight aria-hidden="true" className="size-4 shrink-0 text-muted-foreground" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section aria-labelledby="training-jobs-heading" className="bi-card">
            <div className="flex items-center justify-between gap-2 border-b bg-muted px-4 py-3">
              <h2 id="training-jobs-heading" className="flex items-center gap-2 font-semibold"><Activity aria-hidden="true" className="size-4 text-primary" />Training jobs</h2>
              {liveRuns && <Badge variant="secondary">{jobs.filter(job => job.status !== "failed").length} active</Badge>}
            </div>
            {checkingJobs && <div role="status" className="space-y-2 p-4 text-sm text-muted-foreground">Checking training jobs…<Skeleton className="mt-2 h-8" /></div>}
            {partialJobs && <p role="status" className="px-4 py-3 text-sm text-muted-foreground">Live job status is unavailable for {liveRuns?.size ? "some projects" : "your projects"}.</p>}
            {!checkingJobs && !partialJobs && !jobs.length && <p className="px-4 py-5 text-sm text-muted-foreground">No queued or running jobs.</p>}
            {jobs.length > 0 && (
              <ul className="max-h-80 divide-y overflow-auto">
                {jobs.map(job => (
                  <li key={job.id}>
                    <button type="button" onClick={() => onOpenProject(job.project.id, "train")} className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left hover:bg-muted/60">
                      <span className="min-w-0">
                        <span className="block truncate text-sm font-medium">{job.project.name}</span>
                        <span className="block truncate text-[13px] text-muted-foreground">{[job.problemType.replaceAll("_", " "), job.targetColumn].filter(Boolean).join(" · ")}</span>
                      </span>
                      <Badge variant={job.status === "failed" ? "destructive" : "secondary"}>{job.status === "failed" ? "Failed" : job.status === "running" ? "Running" : "Queued"}</Badge>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      </div>

      <Dialog open={Boolean(renameTarget)} onOpenChange={(open) => { if (!open) setRenameTarget(null); }}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Rename project</DialogTitle>
            <DialogDescription>Update the display name for this workspace project.</DialogDescription>
          </DialogHeader>
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              const nextName = renameValue.trim();
              if (!renameTarget || !nextName || !onRenameProject) return;
              setMutating(true);
              try {
                await onRenameProject(renameTarget.id, nextName);
                toast.success(`Renamed project to "${nextName}"`);
                setRenameTarget(null);
              } catch (err: any) {
                toast.error(err?.message || "Failed to rename project");
              } finally {
                setMutating(false);
              }
            }}
            className="space-y-4"
          >
            <Input
              aria-label="Project name"
              value={renameValue}
              onChange={(e) => setRenameValue(e.target.value)}
              maxLength={120}
              autoFocus
            />
            <DialogFooter>
              <Button type="button" variant="outline" onClick={() => setRenameTarget(null)}>Cancel</Button>
              <Button type="submit" disabled={mutating || !renameValue.trim()}>
                {mutating ? "Saving…" : "Save"}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <AlertDialog open={Boolean(deleteTarget)} onOpenChange={(open) => { if (!open) setDeleteTarget(null); }}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete “{deleteTarget?.name}”?</AlertDialogTitle>
            <AlertDialogDescription>
              This removes the project, local datasets, models, and deployments from your workspace.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={mutating}>Cancel</AlertDialogCancel>
            <AlertDialogAction
              disabled={mutating}
              onClick={async () => {
                if (!deleteTarget || !onDeleteProject) return;
                setMutating(true);
                try {
                  await onDeleteProject(deleteTarget.id);
                  toast.success(`Deleted "${deleteTarget.name}"`);
                  setDeleteTarget(null);
                } catch (err: any) {
                  toast.error(err?.message || "Failed to delete project");
                } finally {
                  setMutating(false);
                }
              }}
            >
              {mutating ? "Deleting…" : "Delete project"}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <section aria-label="Quick actions" className="flex flex-wrap items-center gap-2 border-t pt-4">
        <h2 className="px-1 text-sm font-semibold">Workspace tools</h2>
        <Button size="sm" variant="outline" onClick={onOpenMlOps}><Database />Data Studio</Button>
        <Button size="sm" variant="outline" onClick={onOpenLlmOps}><Cpu />LLM Ops</Button>
        <Button size="sm" variant="outline" onClick={onOpenCommandPalette}><Search />Search workspace</Button>
      </section>

    </main>
  );
}
