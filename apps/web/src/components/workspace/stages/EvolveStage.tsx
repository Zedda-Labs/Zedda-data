"use client";

import { useState } from "react";
import { useAutoSage } from "@/lib/store";
import { RefreshCw, Loader2, TrendingUp, GitCompareArrows, History, Zap, CheckCircle2 } from "lucide-react";
import { toast } from "sonner";

export function EvolveStage() {
  const { currentProjectId, projects, triggerRetrain } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);
  const [retraining, setRetraining] = useState(false);

  if (!project || !project.trainingRun) {
    return <div className="text-sm text-stone-500">Train a model first.</div>;
  }

  const latestDrift = project.driftReports[project.driftReports.length - 1];
  const needsRetrain = latestDrift?.retrainingRecommended;

  const handleRetrain = async () => {
    setRetraining(true);
    try {
      await triggerRetrain();
      toast.success("Retraining complete — new model version ready");
    } catch (e: any) {
      toast.error(`Retrain failed: ${e?.message || e}`);
    } finally {
      setRetraining(false);
    }
  };

  return (
    <div className="space-y-6 max-w-6xl">
      <div>
        <h2 className="text-lg font-semibold">Continuous Evolution</h2>
        <p className="text-sm text-stone-500 mt-0.5">Retrain models when drift is detected. Track improvements over time.</p>
      </div>

      {/* Status banner */}
      <div className={`border rounded-md p-4 flex items-center gap-4 ${
        needsRetrain ? "border-red-200 bg-red-50" : "border-emerald-200 bg-emerald-50"
      }`}>
        {needsRetrain ? <Zap className="w-6 h-6 text-red-500" /> : <CheckCircle2 className="w-6 h-6 text-emerald-500" />}
        <div>
          <p className="text-sm font-medium">
            {needsRetrain ? "Retraining recommended based on drift analysis" : "Models are up-to-date"}
          </p>
          <p className="text-xs text-stone-600 mt-0.5">
            {needsRetrain
              ? `Drift score ${latestDrift.overallDriftScore.toFixed(2)} exceeded threshold. Retrain to maintain performance.`
              : "Continue monitoring. AutoSage will alert you when drift requires retraining."}
          </p>
        </div>
        <button
          onClick={handleRetrain}
          disabled={retraining}
          className="ml-auto text-xs px-3 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800 flex items-center gap-1.5 disabled:opacity-50"
        >
          {retraining ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
          {retraining ? "Retraining…" : "Trigger Retrain"}
        </button>
      </div>

      {/* Retraining impact */}
      <div className="border border-stone-200 rounded-md p-4">
        <h3 className="text-xs font-medium mb-3 flex items-center gap-2">
          <TrendingUp className="w-4 h-4 text-stone-500" />
          Continuous Learning Pipeline
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
          <Step number={1} title="Detect" desc="AutoSage continuously monitors production data for drift using PSI and KS tests." />
          <Step number={2} title="Validate" desc="When drift exceeds threshold, the system validates the new training data quality." />
          <Step number={3} title="Retrain" desc="A new model version is trained using the same AutoML pipeline and configuration." />
          <Step number={4} title="Compare" desc="The new version is compared against the deployed version on key metrics." />
        </div>
        <div className="mt-4 border-t border-stone-100 pt-3 text-[11px] text-stone-500">
          <p className="font-medium text-stone-600">Auto-promotion policy:</p>
          <p className="mt-1">If the new model outperforms the current one by more than 2% on the primary metric and is not overfit, AutoSage auto-deploys the new version (with rollback available). Otherwise, the current version is preserved and the retraining attempt is logged.</p>
        </div>
      </div>

      {/* Model version history */}
      <div className="border border-stone-200 rounded-md">
        <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
          <History className="w-4 h-4 text-stone-500" />
          <span className="text-xs font-medium">Model Versions</span>
        </div>
        <div className="divide-y divide-stone-100">
          <ModelVersionRow
            version="Current"
            modelName={project.trainingRun.models.find(m => m.isBest)?.name || ""}
            score={project.trainingRun.models.find(m => m.isBest)?.testScore || 0}
            timestamp={project.trainingRun.completedAt}
            isCurrent={true}
          />
          {project.driftReports.map((r, i) => (
            <ModelVersionRow
              key={r.id}
              version={`After drift #${i + 1}`}
              modelName="(post-retrain check)"
              score={r.overallDriftScore}
              timestamp={r.generatedAt}
              driftDetected={r.driftDetected}
              retrainingRecommended={r.retrainingRecommended}
            />
          ))}
        </div>
      </div>

      {/* Comparison view */}
      {project.deployments.length > 1 && (
        <div className="border border-stone-200 rounded-md p-4">
          <h3 className="text-xs font-medium mb-3 flex items-center gap-2">
            <GitCompareArrows className="w-4 h-4 text-stone-500" />
            Version Comparison
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-stone-200 text-stone-500 text-left">
                  <th className="px-3 py-2 font-medium">Version</th>
                  <th className="px-3 py-2 font-medium">Model</th>
                  <th className="px-3 py-2 font-medium text-right">Predictions</th>
                  <th className="px-3 py-2 font-medium text-right">Latency p50</th>
                  <th className="px-3 py-2 font-medium text-right">Latency p95</th>
                  <th className="px-3 py-2 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-100">
                {project.deployments.map(d => (
                  <tr key={d.id} className="hover:bg-stone-50">
                    <td className="px-3 py-2 font-mono">{d.version}</td>
                    <td className="px-3 py-2">{d.modelName}</td>
                    <td className="px-3 py-2 text-right tabular-nums">{d.predictionCount}</td>
                    <td className="px-3 py-2 text-right tabular-nums">{d.latencyMsP50.toFixed(1)}ms</td>
                    <td className="px-3 py-2 text-right tabular-nums">{d.latencyMsP95.toFixed(1)}ms</td>
                    <td className="px-3 py-2">
                      <span className={`text-[10px] px-1.5 py-0.5 rounded ${
                        d.status === "active" ? "bg-emerald-100 text-emerald-700" :
                        d.status === "rolled_back" ? "bg-stone-100 text-stone-500" : "bg-red-100 text-red-700"
                      }`}>{d.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Workflow completion */}
      <div className="border border-stone-300 rounded-md p-4 bg-stone-50 text-center">
        <CheckCircle2 className="w-8 h-8 mx-auto text-emerald-500 mb-2" />
        <p className="text-sm font-medium">Workflow complete</p>
        <p className="text-xs text-stone-500 mt-1">
          You&apos;ve reached the end of AutoSage&apos;s automated workflow. Your model is deployed and being monitored.
          The system will continue to learn and recommend improvements over time.
        </p>
        <div className="mt-3 flex justify-center gap-2">
          <button
            onClick={() => useAutoSage.getState().navigateStage("source")}
            className="text-xs px-3 py-1.5 border border-stone-300 rounded hover:bg-white"
          >
            Start a new project →
          </button>
        </div>
      </div>
    </div>
  );
}

function Step({ number, title, desc }: { number: number; title: string; desc: string }) {
  return (
    <div className="flex items-start gap-2">
      <div className="w-6 h-6 rounded-full bg-stone-900 text-white text-xs flex items-center justify-center shrink-0">
        {number}
      </div>
      <div>
        <p className="text-xs font-medium">{title}</p>
        <p className="text-[11px] text-stone-500 leading-snug">{desc}</p>
      </div>
    </div>
  );
}

function ModelVersionRow({
  version, modelName, score, timestamp, isCurrent, driftDetected, retrainingRecommended,
}: any) {
  return (
    <div className="px-4 py-2 flex items-center gap-3 text-xs">
      <span className="font-mono font-medium">{version}</span>
      <span className="text-stone-500">{modelName}</span>
      <span className="font-mono ml-auto">{typeof score === "number" ? score.toFixed(4) : score}</span>
      <span className="text-stone-400">{new Date(timestamp).toLocaleString()}</span>
      {isCurrent && <span className="text-[10px] px-1.5 py-0.5 bg-emerald-100 text-emerald-700 rounded">current</span>}
      {driftDetected && <span className="text-[10px] px-1.5 py-0.5 bg-amber-100 text-amber-700 rounded">drift</span>}
      {retrainingRecommended && <span className="text-[10px] px-1.5 py-0.5 bg-red-100 text-red-700 rounded">retrain</span>}
    </div>
  );
}
