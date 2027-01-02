"use client";

import { useState } from "react";
import { useAutoSage } from "@/lib/store";
import { AlertChannelsCard } from "@/components/workspace/AlertChannelsCard";
import { Activity, Loader2, AlertTriangle, CheckCircle2, Play, TrendingUp, Zap, Rocket, ArrowRight } from "lucide-react";
import { toast } from "sonner";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
} from "recharts";
import { cn } from "@/lib/utils";

const DRIFT_COLORS = {
  none: "#10b981",
  low: "#f59e0b",
  medium: "#f97316",
  high: "#dc2626",
};

export function MonitorStage() {
  const { currentProjectId, projects, runDriftCheck, navigateStage, deployModel } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);
  const [running, setRunning] = useState(false);
  const [quickDeploying, setQuickDeploying] = useState(false);
  const [selectedDepId, setSelectedDepId] = useState<string>("");

  if (!project) return null;

  const activeDeployments = project.deployments.filter(d => d.status === "active");
  const allDeployments = project.deployments;

  // Quick deploy the best model directly from Monitor stage
  const handleQuickDeploy = async () => {
    if (!project.trainingRun) {
      toast.error("No trained model available. Go to Train stage first.");
      return;
    }
    const bestModel = project.trainingRun.models.find(m => m.isBest && m.status === "trained");
    if (!bestModel) {
      toast.error("No best model found. Go to Train stage first.");
      return;
    }
    setQuickDeploying(true);
    try {
      const dep = await deployModel(bestModel.id);
      if (dep) {
        toast.success(`Quick-deployed ${bestModel.name} as ${dep.version}`);
      }
    } catch (e: any) {
      toast.error(`Quick deploy failed: ${e?.message || e}`);
    } finally {
      setQuickDeploying(false);
    }
  };

  if (activeDeployments.length === 0) {
    // Check if there are any trained models to deploy
    const hasTrainedModel = project.trainingRun?.models.some(m => m.status === "trained");

    return (
      <div className="space-y-6 max-w-6xl">
        <div>
          <h2 className="workspace-title">Monitor Production Drift</h2>
          <p className="text-sm text-muted-foreground mt-0.5">Detect data and concept drift. Get retraining recommendations before performance degrades.</p>
        </div>

        <div className="border border-border bg-card shadow-xs rounded-md p-8 text-center space-y-4">
          <Activity className="w-8 h-8 mx-auto text-muted-foreground mb-2" />
          <p className="text-sm text-muted-foreground font-medium">No active deployment to monitor</p>
          <p className="text-xs text-muted-foreground max-w-md mx-auto">
            {allDeployments.length > 0
              ? `You have ${allDeployments.length} deployment(s) but none are active. They may have been rolled back. Deploy a new model to start monitoring.`
              : "Deploy a model first to start monitoring drift. You can deploy from the Deploy stage or quick-deploy the best model below."}
          </p>

          <div className="flex items-center justify-center gap-2 pt-2">
            {hasTrainedModel && (
              <button
                onClick={handleQuickDeploy}
                disabled={quickDeploying}
                className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1.5 disabled:opacity-50"
              >
                {quickDeploying ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Rocket className="w-3.5 h-3.5" />}
                {quickDeploying ? "Deploying…" : "Quick Deploy Best Model"}
              </button>
            )}
            <button
              onClick={() => navigateStage("deploy")}
              className="text-xs px-3 py-1.5 border border-border rounded hover:bg-muted flex items-center gap-1.5"
            >
              Go to Deploy <ArrowRight className="w-3 h-3" />
            </button>
          </div>

          {!hasTrainedModel && (
            <p className="text-[13px] text-muted-foreground pt-2">
              No trained model found. Go to <button onClick={() => navigateStage("train")} className="text-muted-foreground underline hover:text-foreground">Train stage</button> first.
            </p>
          )}
        </div>
      </div>
    );
  }

  const activeDep = activeDeployments.find(d => d.id === selectedDepId) || activeDeployments[0];
  const latestReport = project.driftReports[0];
  const depFeedbacks = (project.feedbacks || []).filter(f => f.deploymentId === activeDep.id);
  const evalFb = depFeedbacks.filter(f => f.isCorrect !== null && f.isCorrect !== undefined);
  const fbCorrect = evalFb.filter(f => f.isCorrect).length;

  const handleRunDrift = async () => {
    setRunning(true);
    try {
      await runDriftCheck(activeDep.id);
      toast.success("Live drift report generated");
    } catch (e: any) {
      toast.error(`Drift check failed: ${e?.message || e}`);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6 max-w-6xl">
      <div>
        <h2 className="workspace-title">Monitor Production Drift</h2>
        <p className="text-sm text-muted-foreground mt-0.5">Detect real data and prediction drift using quantile PSI and 2-sample KS tests.</p>
      </div>

      {/* Live drift analysis control */}
      <div className="border border-border rounded-md p-4 flex flex-wrap items-center gap-3">
        <div className="min-w-0">
          <p className="text-[13px] text-muted-foreground uppercase tracking-wider">Live Statistical Drift Monitor</p>
          <p className="text-xs text-muted-foreground mt-0.5">
            Active deployment <span className="font-mono font-medium">{activeDep.version}</span> ({activeDep.stage || "production"} · {activeDep.predictionCount} logged predictions) compared against training baseline.
          </p>
        </div>

        <div className="ml-auto flex flex-wrap items-center gap-2">
          {activeDeployments.length > 1 && (
            <select
              value={activeDep.id}
              onChange={e => setSelectedDepId(e.target.value)}
              className="text-xs px-2.5 py-1.5 border border-border rounded bg-white font-mono"
              aria-label="Select monitored deployment"
            >
              {activeDeployments.map(d => (
                <option key={d.id} value={d.id}>
                  {d.version} · {d.modelName} ({d.stage || "production"})
                </option>
              ))}
            </select>
          )}
          {evalFb.length > 0 && (
            <span className="text-[13px] font-mono px-2 py-1 rounded bg-emerald-50 border border-emerald-200 text-emerald-700">
              Ground-Truth Accuracy: {((fbCorrect / evalFb.length) * 100).toFixed(1)}% ({fbCorrect}/{evalFb.length})
            </span>
          )}
          <button
            onClick={() => navigateStage("evolve")}
            className="text-xs px-2.5 py-1.5 border border-border rounded hover:bg-muted text-foreground"
          >
            Registry →
          </button>
          <button
            onClick={handleRunDrift}
            disabled={running}
            className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1.5 disabled:opacity-50 shrink-0"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {running ? "Analyzing…" : "Run Drift Check"}
          </button>
        </div>
      </div>

      {/* Latest report summary */}
      {latestReport && (
        <>
          <div className={cn(
            "border rounded-md p-4 flex items-center gap-4",
            latestReport.driftDetected
              ? latestReport.retrainingRecommended ? "border-red-200 bg-red-50" : "border-amber-200 bg-amber-50"
              : "border-emerald-200 bg-emerald-50"
          )}>
            {latestReport.driftDetected ? (
              <AlertTriangle className="w-6 h-6 text-amber-500" />
            ) : (
              <CheckCircle2 className="w-6 h-6 text-emerald-500" />
            )}
            <div>
              <p className="text-sm font-medium">
                {latestReport.driftDetected
                  ? latestReport.retrainingRecommended ? "Critical drift detected — retraining recommended" : "Drift detected"
                  : "No drift detected"}
              </p>
              <p className="text-xs text-muted-foreground mt-0.5">{latestReport.recommendation}</p>
            </div>
            <div className="ml-auto text-right">
              <p className="text-[13px] text-muted-foreground uppercase">Overall Drift Score</p>
              <p className="text-lg font-bold tabular-nums">{latestReport.overallDriftScore.toFixed(2)}</p>
            </div>
          </div>

          {/* Report stats */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <StatCard label="Baseline rows" value={latestReport.baselineRowCount} />
            <StatCard label="Current rows" value={latestReport.currentRowCount} />
            <StatCard label="Features drifted" value={latestReport.featureDrift.filter(f => f.driftLevel !== "none").length} />
            <StatCard label="Prediction drift PSI" value={latestReport.predictionDrift.psi.toFixed(4)} />
          </div>

          {/* Feature drift chart */}
          <div className="border border-border rounded-md p-4">
            <h3 className="workspace-heading mb-3">Feature-level Drift (PSI)</h3>
            <ResponsiveContainer width="100%" height={Math.max(200, latestReport.featureDrift.length * 30)}>
              <BarChart data={latestReport.featureDrift.map(f => ({
                feature: f.feature.length > 25 ? f.feature.substring(0, 23) + "…" : f.feature,
                psi: f.psi,
                level: f.driftLevel,
                fill: DRIFT_COLORS[f.driftLevel as keyof typeof DRIFT_COLORS],
              }))} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis type="number" tick={{ fontSize: 10 }} />
                <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={165} />
                <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: any) => Number(v ?? 0).toFixed(4)} />
                <Bar dataKey="psi" fill="#1f2937" />
              </BarChart>
            </ResponsiveContainer>
            <div className="mt-3 flex items-center gap-3 text-[13px] text-muted-foreground">
              {Object.entries(DRIFT_COLORS).map(([level, color]) => (
                <div key={level} className="flex items-center gap-1">
                  <div className="w-2 h-2 rounded-sm" style={{ backgroundColor: color }} />
                  <span>{level}</span>
                </div>
              ))}
              <div className="ml-auto text-muted-foreground">PSI thresholds: &lt;0.05 (none), &lt;0.1 (low), &lt;0.25 (medium), ≥0.25 (high)</div>
            </div>
          </div>

          {/* Prediction drift */}
          <div className="border border-border rounded-md p-4">
            <h3 className="workspace-heading mb-3">Prediction Distribution Drift</h3>
            <div className="grid grid-cols-3 gap-3">
              <div>
                <p className="text-[13px] text-muted-foreground uppercase">PSI</p>
                <p className="text-sm font-mono tabular-nums">{latestReport.predictionDrift.psi.toFixed(4)}</p>
              </div>
              <div>
                <p className="text-[13px] text-muted-foreground uppercase">Level</p>
                <p className="text-sm font-medium" style={{ color: DRIFT_COLORS[latestReport.predictionDrift.driftLevel as keyof typeof DRIFT_COLORS] }}>
                  {latestReport.predictionDrift.driftLevel}
                </p>
              </div>
              <div>
                <p className="text-[13px] text-muted-foreground uppercase">Distribution shift</p>
                <p className="text-sm font-mono tabular-nums">{latestReport.predictionDrift.distributionShift.toFixed(4)}</p>
              </div>
            </div>
          </div>

          {/* Top drifted features list */}
          {latestReport.featureDrift.filter(f => f.driftLevel !== "none").length > 0 && (
            <div className="border border-border rounded-md">
              <div className="bg-muted px-4 py-2 border-b border-border flex items-center gap-2">
                <TrendingUp className="w-4 h-4 text-muted-foreground" />
                <span className="text-xs font-medium">Top Drifted Features</span>
              </div>
              <div className="divide-y divide-border">
                {latestReport.featureDrift
                  .filter(f => f.driftLevel !== "none")
                  .sort((a, b) => b.psi - a.psi)
                  .map((f, i) => (
                    <div key={i} className="px-4 py-2 flex items-center gap-3">
                      <div className="w-2 h-2 rounded-sm" style={{ backgroundColor: DRIFT_COLORS[f.driftLevel as keyof typeof DRIFT_COLORS] }} />
                      <span className="text-xs font-mono">{f.feature}</span>
                      <span className="ml-auto text-xs font-mono">PSI: {f.psi.toFixed(4)}</span>
                      <span className="text-xs font-mono text-muted-foreground">KS: {f.ksStat.toFixed(4)}</span>
                      <span className="text-xs font-mono text-muted-foreground">p: {f.ksPValue.toFixed(4)}</span>
                    </div>
                  ))}
              </div>
            </div>
          )}

          {/* Retraining action */}
          {latestReport.retrainingRecommended && (
            <div className="border border-amber-300 bg-amber-50 rounded-md p-4 flex items-center gap-3">
              <Zap className="w-5 h-5 text-amber-600" />
              <div>
                <p className="text-sm font-medium text-amber-900">Retraining recommended</p>
                <p className="text-xs text-amber-700 mt-0.5">Continue to the Evolve stage to retrain on the latest data.</p>
              </div>
              <button
                onClick={() => navigateStage("evolve")}
                className="ml-auto text-xs px-3 py-1.5 bg-amber-600 text-white rounded hover:bg-amber-700"
              >
                Go to Evolve →
              </button>
            </div>
          )}
        </>
      )}

      {/* History */}
      {project.driftReports.length > 1 && (
        <div className="border border-border rounded-md">
          <div className="bg-muted px-4 py-2 border-b border-border">
            <span className="text-xs font-medium">Drift Check History ({project.driftReports.length})</span>
          </div>
          <div className="divide-y divide-border">
            {project.driftReports.map((r, i) => (
              <div key={r.id} className="px-4 py-2 flex items-center gap-3 text-xs">
                <span className="font-mono text-muted-foreground">#{project.driftReports.length - i}</span>
                <span className="text-muted-foreground">{new Date(r.generatedAt).toLocaleString()}</span>
                <span className="font-mono">score: {r.overallDriftScore.toFixed(2)}</span>
                <span className={r.driftDetected ? "text-amber-600" : "text-emerald-600"}>
                  {r.driftDetected ? "drift detected" : "no drift"}
                </span>
                {r.retrainingRecommended && <span className="text-red-600">· retrain recommended</span>}
              </div>
            ))}
          </div>
        </div>
      )}

      <AlertChannelsCard projectId={project.id} />
    </div>
  );
}

function StatCard({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="border border-border rounded-md p-3">
      <p className="text-[13px] text-muted-foreground uppercase tracking-wider">{label}</p>
      <p className="text-lg font-semibold tabular-nums">{value}</p>
    </div>
  );
}
