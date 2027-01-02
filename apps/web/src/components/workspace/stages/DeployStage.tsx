"use client";

import { useState, useEffect } from "react";
import { useAutoSage } from "@/lib/store";
import * as api from "@/lib/api";
import { BatchShadowWorkbench } from "@/components/workspace/BatchShadowWorkbench";
import { FeatureStoreCard } from "@/components/workspace/FeatureStoreCard";
import { LowCodeEditor } from "@/components/workspace/LowCodeEditor";
import { Rocket, Loader2, Terminal, Copy, ArrowLeft, Play, Clock, Download, Key, ShieldCheck, CheckCircle2, XCircle, Code2, Layers, Split, Sliders, DatabaseZap } from "lucide-react";
import { toast } from "sonner";
import { copyToClipboard } from "@/lib/utils";

export function DeployStage() {
  const { currentProjectId, projects, deployModel, rollbackDeployment, predict, predictVision, submitFeedback, navigateStage, backendDeployments, refreshProjectDetail, exportPythonScript, exportModelOnnx } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [deployStage, setDeployStage] = useState<"production" | "staging">("production");
  const [deploying, setDeploying] = useState(false);
  const [activeTab, setActiveTab] = useState<"deployments" | "test" | "feature_store" | "batch" | "shadow" | "curl" | "sdk" | "logs">("deployments");
  const [testInput, setTestInput] = useState<string>("{}");
  const [testEntityId, setTestEntityId] = useState<string>("");
  const [testImageFile, setTestImageFile] = useState<File | null>(null);
  const [testImageUrl, setTestImageUrl] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<any>(null);
  const [testing, setTesting] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [feedbackDrafts, setFeedbackDrafts] = useState<Record<string, string>>({});
  const [submittingFbId, setSubmittingFbId] = useState<string | null>(null);
  const [thresholdOverrides, setThresholdOverrides] = useState<Record<string, number>>({});
  const [labelMapOverrides, setLabelMapOverrides] = useState<Record<string, string>>({});
  const [savingPostProc, setSavingPostProc] = useState(false);

  const handleTestImageChange = (file: File | null) => {
    setTestImageFile(file);
    setTestImageUrl(prev => {
      if (prev) URL.revokeObjectURL(prev);
      return file ? URL.createObjectURL(file) : null;
    });
  };

  useEffect(() => {
    return () => {
      if (testImageUrl) URL.revokeObjectURL(testImageUrl);
    };
  }, [testImageUrl]);

  const activeDeployment = project?.deployments.find(d => d.status === "active");
  const activeDepKey = activeDeployment?.id || "__default__";
  const thresholdDraft =
    thresholdOverrides[activeDepKey] ??
    (typeof activeDeployment?.decisionThreshold === "number" ? activeDeployment.decisionThreshold : 0.5);
  const setThresholdDraft = (val: number) =>
    setThresholdOverrides(prev => ({ ...prev, [activeDepKey]: val }));
  const labelMapJson =
    labelMapOverrides[activeDepKey] ??
    (activeDeployment?.labelMap && Object.keys(activeDeployment.labelMap).length > 0
      ? JSON.stringify(activeDeployment.labelMap, null, 2)
      : '{\n  "0": "0",\n  "1": "1"\n}');
  const setLabelMapJson = (val: string) =>
    setLabelMapOverrides(prev => ({ ...prev, [activeDepKey]: val }));

  const trackedDeps = currentProjectId ? (backendDeployments[currentProjectId] || []) : [];
  const backendDeps = trackedDeps.length > 0
    ? trackedDeps
    : (project?.deployments || [])
        .filter(d => d.apiKey || d.curlExample)
        .map(d => ({
          id: d.id,
          apiKey: d.apiKey || "",
          version: d.version,
          curlExample: d.curlExample || "",
        }));

  if (!project || !project.trainingRun) {
    return <div className="text-sm text-muted-foreground">Train a model first.</div>;
  }

  const trainedModels = project.trainingRun.models.filter(m => m.status === "trained");
  const best = trainedModels.find(m => m.isBest);
  const defaultModelId = selectedModelId || best?.id || trainedModels[0]?.id || "";

  const handleDeploy = async () => {
    if (!defaultModelId) {
      toast.error("Select a model to deploy");
      return;
    }
    const tabAtSubmission = activeTab;
    setDeploying(true);
    let dep;
    try {
      dep = await deployModel(defaultModelId, deployStage);
    } catch (e: any) {
      toast.error(`Deploy failed: ${e?.message || e}`);
      setDeploying(false);
      return;
    }
    setDeploying(false);
    if (dep) {
      toast.success(`Deployed as ${dep.version} — Real API endpoint generated ✓`);
      setActiveTab(current => current === tabAtSubmission ? "curl" : current);
      const sample: any = {};
      dep.schema.input.forEach(f => sample[f.name] = 0);
      setTestInput(JSON.stringify(sample, null, 2));
    }
  };

  const isVisionModel = project.trainingRun.problemType === "vision";

  const handleTest = async () => {
    const activeDep = project.deployments.find(d => d.status === "active");
    if (!activeDep) {
      toast.error("No active deployment to test");
      return;
    }
    setTesting(true);
    try {
      if (isVisionModel) {
        if (!testImageFile) {
          toast.error("Select an image file to run Vision CNN prediction");
          setTesting(false);
          return;
        }
        const result = await predictVision(activeDep.id, testImageFile);
        setTestResult(result);
      } else {
        const input = testInput.trim() ? JSON.parse(testInput) : {};
        const result = await predict(
          activeDep.id,
          input,
          testEntityId.trim()
            ? { entityId: testEntityId.trim(), featureViewId: activeDep.featureViewId || undefined }
            : undefined
        );
        setTestResult(result);
      }
    } catch (e: any) {
      toast.error(`Prediction failed: ${e.message}`);
    }
    setTesting(false);
  };

  return (
    <div className="space-y-6 max-w-6xl">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="workspace-title">Deploy Your Model</h2>
          <p className="text-sm text-muted-foreground mt-0.5">Generate a versioned REST endpoint. Test predictions inline. Rollback if needed.</p>
        </div>
        {project.deployments.length > 0 && (
          <button
            onClick={() => navigateStage("monitor")}
            className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90"
          >
            Continue to Monitor →
          </button>
        )}
      </div>

      {/* Deploy new */}
      <div className="bi-card p-4 space-y-3">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
          <div>
            <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Model to deploy</label>
            <select
              value={defaultModelId}
              onChange={e => setSelectedModelId(e.target.value)}
              className="w-full text-xs px-2 py-1 border border-border rounded mt-0.5"
            >
              {trainedModels.map(m => (
                <option key={m.id} value={m.id}>{m.name}{m.isBest ? " (best)" : ""} — {m.testScore.toFixed(4)}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Environment stage</label>
            <select
              value={deployStage}
              onChange={e => setDeployStage(e.target.value as "production" | "staging")}
              className="w-full text-xs px-2 py-1 border border-border rounded mt-0.5"
            >
              <option value="production">Production</option>
              <option value="staging">Staging</option>
            </select>
          </div>
          <div>
            <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Version</label>
            <div className="text-xs px-2 py-1 border border-border rounded mt-0.5 bg-muted font-mono">
              v{project.deployments.length + 1}.0.0
            </div>
          </div>
          <div>
            <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Endpoint path</label>
            <div className="text-xs px-2 py-1 border border-border rounded mt-0.5 bg-muted font-mono truncate">
              /api/v1/predict/{project.id.slice(-8)}/v{project.deployments.length + 1}.0.0
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={handleDeploy}
            disabled={deploying}
            className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1.5 disabled:opacity-50"
          >
            {deploying ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Rocket className="w-3.5 h-3.5" />}
            {deploying ? "Deploying…" : `Deploy to ${deployStage}`}
          </button>
          <button
            onClick={() => navigateStage("evolve")}
            className="text-xs px-3 py-1.5 border border-border rounded hover:bg-muted flex items-center gap-1.5 text-foreground"
          >
            <ShieldCheck className="w-3.5 h-3.5 text-primary" />
            Governance Registry
          </button>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex items-center gap-1 border-b border-border overflow-x-auto pb-px">
        {[
          { id: "deployments", label: "Deployments", icon: Rocket },
          { id: "curl", label: "cURL / API Key", icon: Terminal },
          { id: "sdk", label: "Python SDK", icon: Code2 },
          { id: "test", label: "Test Endpoint", icon: Play },
          { id: "feature_store", label: "Feature Cache (Redis)", icon: DatabaseZap },
          { id: "batch", label: "Batch Benchmark", icon: Layers },
          { id: "shadow", label: "Shadow Compare", icon: Split },
          { id: "logs", label: "Prediction Logs", icon: Clock },
        ].map(t => {
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id as any)}
              className={`flex shrink-0 whitespace-nowrap items-center gap-1.5 px-3 py-2 text-xs border-b-2 transition ${
                activeTab === t.id
                  ? "border-primary text-foreground font-medium"
                  : "border-transparent text-muted-foreground hover:text-foreground"
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {t.label}
            </button>
          );
        })}
        {/* Export Python & ONNX buttons */}
        <div className="ml-auto flex shrink-0 items-center gap-1">
          {defaultModelId && (
            <button
              onClick={async () => {
                setExporting(true);
                try {
                  await exportModelOnnx(defaultModelId);
                } catch (err: any) {
                  toast.error(`ONNX export failed: ${err?.message || err}`);
                } finally {
                  setExporting(false);
                }
              }}
              disabled={exporting}
              className="flex shrink-0 whitespace-nowrap items-center gap-1.5 px-3 py-2 text-xs text-primary hover:text-primary disabled:opacity-50"
            >
              <Download className="w-3.5 h-3.5" />
              Export ONNX
            </button>
          )}
          <button
            onClick={async () => {
              setExporting(true);
              try {
                await exportPythonScript();
              } catch (err: any) {
                toast.error(`Python export failed: ${err?.message || err}`);
              } finally {
                setExporting(false);
              }
            }}
            disabled={exporting}
            className="flex shrink-0 whitespace-nowrap items-center gap-1.5 px-3 py-2 text-xs text-muted-foreground hover:text-foreground disabled:opacity-50"
          >
            {exporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
            Export Python Script
          </button>
        </div>
      </div>

      {/* Tab content */}
      {activeTab === "deployments" && (
        <div className="space-y-2">
          {project.deployments.length === 0 ? (
            <div className="border border-border bg-card shadow-xs rounded-md p-6 text-center">
              <Rocket className="w-6 h-6 mx-auto text-muted-foreground mb-2" />
              <p className="text-sm text-muted-foreground">No deployments yet</p>
              <p className="text-xs text-muted-foreground mt-1">Deploy a model above to get a REST endpoint.</p>
            </div>
          ) : (
            project.deployments.map(d => (
              <div key={d.id} className="border border-border rounded-md p-3">
                <div className="flex items-center gap-3">
                  <div className={`w-2 h-2 rounded-full ${d.status === "active" ? "bg-emerald-500" : "bg-border"}`} />
                  <span className="text-sm font-medium">{d.modelName}</span>
                  <span className="text-xs font-mono text-muted-foreground">{d.version}</span>
                  <span className={`text-[13px] px-1.5 py-0.5 rounded uppercase font-medium ${
                    (d.stage || "production") === "production"
                      ? "bg-accent text-primary"
                      : "bg-amber-100 text-amber-700"
                  }`}>{d.stage || "production"}</span>
                  <span className={`text-[13px] px-1.5 py-0.5 rounded ${
                    d.status === "active" ? "bg-emerald-100 text-emerald-700" :
                    d.status === "rolled_back" ? "bg-muted text-muted-foreground" : "bg-red-100 text-red-700"
                  }`}>{d.status}</span>
                  <span className="text-[13px] text-muted-foreground ml-auto">
                    {new Date(d.createdAt).toLocaleString()}
                  </span>
                </div>
                <div className="mt-2 grid grid-cols-2 md:grid-cols-4 gap-2 text-[13px]">
                  <div>
                    <span className="text-muted-foreground">Endpoint:</span>
                    <code className="ml-1 text-foreground">{d.endpoint}</code>
                  </div>
                  <div>
                    <span className="text-muted-foreground">Predictions:</span>
                    <span className="ml-1 font-mono">{d.predictionCount}</span>
                  </div>
                  <div>
                    <span className="text-muted-foreground">Latency p50:</span>
                    <span className="ml-1 font-mono">{d.latencyMsP50.toFixed(1)}ms</span>
                  </div>
                  <div>
                    <span className="text-muted-foreground">Latency p95:</span>
                    <span className="ml-1 font-mono">{d.latencyMsP95.toFixed(1)}ms</span>
                  </div>
                </div>
                <div className="mt-2 flex items-center gap-2">
                  <button
                    onClick={() => {
                      void copyToClipboard(d.endpoint, "Endpoint copied");
                    }}
                    className="text-[13px] px-2 py-1 border border-border rounded hover:bg-muted flex items-center gap-1"
                  >
                    <Copy className="w-2.5 h-2.5" /> Copy endpoint
                  </button>
                  {d.status === "active" && (
                    <button
                      onClick={async () => {
                        try {
                          await rollbackDeployment(d.id);
                          toast.success("Deployment rolled back");
                        } catch {
                          // error toast emitted by store.rollbackDeployment
                        }
                      }}
                      className="text-[13px] px-2 py-1 border border-border rounded hover:bg-muted flex items-center gap-1 text-amber-600"
                    >
                      <ArrowLeft className="w-2.5 h-2.5" /> Rollback
                    </button>
                  )}
                </div>

                {/* Schema */}
                <details className="mt-2">
                  <summary className="text-[13px] text-muted-foreground cursor-pointer hover:text-foreground">API Schema</summary>
                  <div className="mt-1 grid grid-cols-2 gap-2 text-[13px]">
                    <div>
                      <p className="text-muted-foreground mb-1">Input</p>
                      <pre className="bg-muted p-2 rounded font-mono overflow-x-auto">
                        {JSON.stringify(d.schema.input, null, 2)}
                      </pre>
                    </div>
                    <div>
                      <p className="text-muted-foreground mb-1">Output</p>
                      <pre className="bg-muted p-2 rounded font-mono overflow-x-auto">
                        {JSON.stringify(d.schema.output, null, 2)}
                      </pre>
                    </div>
                  </div>
                </details>
              </div>
            ))
          )}
        </div>
      )}

      {/* cURL / API Key Tab — The #1 investor demo moment */}
      {activeTab === "curl" && (
        <div className="space-y-4">
          {backendDeps.length === 0 ? (
            <div className="text-xs text-muted-foreground p-4 text-center">Deploy a model first to get your API key and cURL command.</div>
          ) : (
            backendDeps.slice().reverse().map(dep => (
              <div key={dep.id} className="border border-border rounded-md overflow-hidden">
                <div className="bg-muted px-4 py-2 border-b border-border flex items-center gap-2">
                  <Key className="w-3.5 h-3.5 text-muted-foreground" />
                  <span className="text-xs font-medium">Deployment {dep.version}</span>
                  <span className="text-[13px] px-1.5 py-0.5 bg-emerald-100 text-emerald-700 rounded ml-auto">Live</span>
                </div>
                <div className="p-3 space-y-3">
                  {/* API Key */}
                  <div>
                    <p className="text-[13px] text-muted-foreground uppercase tracking-wider mb-1">API Key</p>
                    <div className="flex items-center gap-2">
                      <code className="flex-1 text-[13px] font-mono bg-muted border border-border text-foreground px-3 py-1.5 rounded truncate">
                        {dep.apiKey}
                      </code>
                      <button
                        onClick={() => { void copyToClipboard(dep.apiKey, "API key copied"); }}
                        className="text-[13px] px-2 py-1.5 border border-border rounded hover:bg-muted flex items-center gap-1 shrink-0"
                      >
                        <Copy className="w-2.5 h-2.5" /> Copy
                      </button>
                    </div>
                  </div>
                  {/* cURL Example */}
                  <div>
                    <p className="text-[13px] text-muted-foreground uppercase tracking-wider mb-1">cURL Command — Run this in your Terminal</p>
                    <div className="relative">
                      <pre className="text-[13px] font-mono bg-muted border border-border text-foreground p-3 rounded overflow-x-auto whitespace-pre-wrap">
                        {dep.curlExample}
                      </pre>
                      <button
                        onClick={() => { void copyToClipboard(dep.curlExample, "cURL command copied!"); }}
                        className="absolute top-2 right-2 text-[13px] px-2 py-1 bg-card border border-border text-foreground rounded hover:bg-muted flex items-center gap-1"
                      >
                        <Copy className="w-2.5 h-2.5" /> Copy
                      </button>
                    </div>
                  </div>
                  {/* Expected Response */}
                  <div>
                    <p className="text-[13px] text-muted-foreground uppercase tracking-wider mb-1">Expected Response</p>
                    <pre className="text-[13px] font-mono bg-muted text-foreground p-3 rounded">{JSON.stringify(
                      isVisionModel
                        ? {
                            deployment_id: dep.id,
                            prediction: "defect",
                            confidence: 0.94,
                            latency_ms: 24.1,
                            timestamp: "2026-01-01T00:00:00.000Z",
                          }
                        : project.trainingRun?.problemType === "regression"
                        ? {
                            deployment_id: dep.id,
                            prediction: 42.85,
                            latency_ms: 11.2,
                            timestamp: "2026-01-01T00:00:00.000Z",
                          }
                        : {
                            deployment_id: dep.id,
                            prediction: 1,
                            probability: 0.87,
                            latency_ms: 12.4,
                            timestamp: "2026-01-01T00:00:00.000Z",
                          },
                      null,
                      2
                    )}</pre>
                  </div>
                </div>
              </div>
            ))
          )}
        </div>
      )}

      {activeTab === "sdk" && (
        <div className="bi-card p-4 space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <div>
              <h3 className="workspace-heading flex items-center gap-1.5 text-foreground">
                <Code2 className="w-4 h-4 text-primary" />
                AutoSage Python Developer SDK (`autosage`)
              </h3>
              <p className="text-[13px] text-muted-foreground mt-0.5">
                Install locally with <code className="bg-muted px-1 py-0.5 rounded">pip install -e packages/sdk-python</code> and integrate in 5 lines.
              </p>
            </div>
          </div>

          {(() => {
            const latestDep = backendDeps[0];
            const regName = project.registeredModels?.[0]?.name || "ChurnChampion";
            const publicOrigin = api.getPublicApiOrigin();
            const featSample = (project.trainingRun?.featureColumns || []).slice(0, 4).reduce((acc, col) => {
              acc[col] = 0;
              return acc;
            }, {} as Record<string, any>);
            const sdkSnippet = isVisionModel
              ? `from autosage import AutoSageClient

client = AutoSageClient(
    base_url="${publicOrigin}",
    api_key="${latestDep?.apiKey || "sec_live_your_key"}",
    project_id="${project.id}",
)

result = client.predict_image(
    deployment_id="${latestDep?.id || "deployment-id"}",
    image="sample_inspection.png",
)
print(result.prediction, result.probability, result.probabilities)

# Or score up to 64 images in one vectorized micro-batch:
# batch = client.predict_images_batch(deployment_id="${latestDep?.id || "deployment-id"}", images=["img1.png", "img2.png"])

client.log_feedback(result.deployment_id, actual="clean_surface", prediction_id=result.prediction_id)`
              : `from autosage import AutoSageClient

client = AutoSageClient(
    base_url="${publicOrigin}",
    api_key="${latestDep?.apiKey || "sec_live_your_key"}",
    project_id="${project.id}",
)

# Predict via Deployment ID or dynamically via stage ("production" / "staging")
result = client.predict(
    ${latestDep?.id ? `deployment_id="${latestDep.id}",` : `model="${regName}", stage="production",`}
    inputs=${JSON.stringify(featSample)},
)
print("Prediction:", result.prediction, "Confidence:", result.probability)

# Vectorized micro-batch (up to 500 records per request):
# batch = client.predict_batch(
#     ${latestDep?.id ? `deployment_id="${latestDep.id}",` : `model="${regName}", stage="production",`}
#     records=[${JSON.stringify(featSample)}],
# )

# Close production monitoring loop with ground-truth feedback
client.log_feedback(
    deployment_id=result.deployment_id,
    prediction_id=result.prediction_id,
    actual=result.prediction,
)`;
            return (
              <div className="relative">
                <pre className="text-[13px] font-mono bg-muted border border-border text-foreground p-4 rounded-md overflow-x-auto leading-relaxed">
                  {sdkSnippet}
                </pre>
                <button
                  onClick={() => {
                    void copyToClipboard(sdkSnippet, "Python SDK snippet copied!");
                  }}
                  className="absolute top-2.5 right-2.5 text-[13px] px-2 py-1 bg-card border border-border text-foreground rounded hover:bg-muted flex items-center gap-1"
                >
                  <Copy className="w-2.5 h-2.5" /> Copy
                </button>
              </div>
            );
          })()}
        </div>
      )}

      {activeTab === "test" && (
        <div className="space-y-3">
          {project.deployments.filter(d => d.status === "active").length === 0 ? (
            <div className="text-xs text-muted-foreground">No active deployment to test.</div>
          ) : (
            <>
              {!isVisionModel && project.trainingRun?.problemType === "classification" && (() => {
                const activeTargetDep = project.deployments.find(d => d.status === "active");
                if (!activeTargetDep) return null;
                return (
                  <details className="bi-card p-3 space-y-2">
                    <summary className="cursor-pointer text-xs font-medium text-foreground flex items-center gap-1.5">
                      <Sliders className="w-3.5 h-3.5 text-primary" />
                      Low-Code Post-Processing (Decision Threshold & Label Map)
                    </summary>
                    <div className="pt-2 space-y-3 border-t border-border">
                      <div>
                        <label className="text-[13px] text-muted-foreground uppercase tracking-wider">
                          Binary Classification Decision Threshold: <span className="font-mono font-semibold text-primary">{thresholdDraft.toFixed(2)}</span>
                        </label>
                        <input
                          type="range"
                          min={0.05}
                          max={0.95}
                          step={0.05}
                          value={thresholdDraft}
                          onChange={e => setThresholdDraft(parseFloat(e.target.value))}
                          className="w-full mt-1"
                        />
                      </div>
                      <div className="space-y-1">
                        <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Output Label Map (JSON)</label>
                        <LowCodeEditor value={labelMapJson} onChange={setLabelMapJson} language="json" height={95} />
                      </div>
                      <button
                        type="button"
                        disabled={savingPostProc}
                        onClick={async () => {
                          let parsedMap: Record<string, any> | null = null;
                          try {
                            parsedMap = JSON.parse(labelMapJson);
                          } catch {
                            toast.error("Invalid label_map JSON");
                            return;
                          }
                          setSavingPostProc(true);
                          try {
                            await api.updateDeploymentPostProcessing(activeTargetDep.id, {
                              decision_threshold: thresholdDraft,
                              label_map: parsedMap,
                            });
                            await refreshProjectDetail();
                            toast.success(`Saved threshold=${thresholdDraft.toFixed(2)} & label map on ${activeTargetDep.version}`);
                          } catch (err: any) {
                            toast.error(`Save failed: ${err?.message || err}`);
                          } finally {
                            setSavingPostProc(false);
                          }
                        }}
                        className="text-xs px-3 py-1 bg-primary text-white rounded hover:bg-primary/90 disabled:opacity-50"
                      >
                        {savingPostProc ? "Saving…" : "Apply Post-Processing Rules"}
                      </button>
                    </div>
                  </details>
                );
              })()}
              {isVisionModel ? (
                <div className="bi-card p-4 space-y-2">
                  <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Test Image Upload (.png / .jpg)</label>
                  <input
                    type="file"
                    accept="image/*"
                    onChange={e => handleTestImageChange(e.target.files?.[0] || null)}
                    className="block text-xs"
                  />
                  {testImageFile && (
                    <p className="text-[13px] text-muted-foreground font-mono">
                      Selected: {testImageFile.name} ({Math.round(testImageFile.size / 1024)} KB)
                    </p>
                  )}
                </div>
              ) : (
                <div className="space-y-2">
                  <div>
                    <label className="text-[13px] text-muted-foreground uppercase tracking-wider">
                      Entity ID (Optional Redis Hydration{project.deployments.find(d => d.status === "active")?.featureViewId ? " · view bound" : ""})
                    </label>
                    <input
                      value={testEntityId}
                      onChange={e => setTestEntityId(e.target.value)}
                      placeholder="Leave blank for raw JSON features, or pass e.g. cust_42 to hydrate from Redis"
                      className="w-full text-xs font-mono px-3 py-1.5 border border-border rounded mt-0.5 bg-white"
                    />
                  </div>
                  <div>
                    <label className="text-[13px] text-muted-foreground uppercase tracking-wider">Request body — features as JSON</label>
                    <textarea
                      value={testInput}
                      onChange={e => setTestInput(e.target.value)}
                      className="w-full text-xs font-mono px-3 py-2 border border-border rounded mt-0.5 h-44"
                      placeholder='{"feature1": 1.0, "feature2": 2.0}'
                    />
                  </div>
                </div>
              )}
              <button
                onClick={handleTest}
                disabled={testing}
                className="text-xs px-3 py-1.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1.5 disabled:opacity-50"
              >
                {testing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                {isVisionModel ? "Classify Image" : "Send Prediction Request"}
              </button>

              {testResult && (
                <div className="border border-border rounded-md p-3 space-y-2">
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <Clock className="w-3 h-3 text-muted-foreground" />
                    <span>Latency: {testResult.latencyMs?.toFixed(2) ?? testResult.latency_ms?.toFixed(2)}ms</span>
                    {testResult.featureCacheHit !== undefined && testResult.featureCacheHit !== null && (
                      <span className="px-1.5 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-700 font-mono text-[13px]">
                        Cache: {testResult.featureCacheHit ? "HIT" : "MISS"} · {testResult.featureLookupMs ?? 0}ms · +{testResult.hydratedFeaturesCount ?? 0} hydrated ({testResult.featureBackend})
                      </span>
                    )}
                    <span className="text-emerald-600">✓ success</span>
                  </div>
                  <div>
                    <p className="text-[13px] text-muted-foreground uppercase mb-1">Response</p>
                    <pre className="text-xs font-mono bg-muted p-2 rounded">
                      {JSON.stringify({
                        prediction: testResult.output ?? testResult.prediction,
                        ...(testResult.probability !== undefined ? { probability: testResult.probability } : {}),
                        ...(testResult.probabilities ? { probabilities: testResult.probabilities } : {}),
                        ...(testResult.boxes ? { boxes: testResult.boxes } : {}),
                      }, null, 2)}
                    </pre>
                  </div>
                  {testImageUrl && Array.isArray(testResult.boxes) && testResult.boxes.length > 0 && (
                    <div>
                      <p className="text-[13px] text-muted-foreground uppercase mb-1">YOLO Bounding-Box Overlay Preview</p>
                      <div className="relative inline-block border border-border rounded overflow-hidden">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={testImageUrl} alt="Detection preview" className="max-h-64 block" />
                        <svg viewBox="0 0 1 1" preserveAspectRatio="none" className="absolute inset-0 w-full h-full pointer-events-none">
                          {testResult.boxes.map((b: any, i: number) => {
                            const [x1, y1, x2, y2] = b.bbox_norm || [0.1, 0.1, 0.4, 0.4];
                            return (
                              <g key={i}>
                                <rect
                                  x={x1}
                                  y={y1}
                                  width={Math.max(0.02, x2 - x1)}
                                  height={Math.max(0.02, y2 - y1)}
                                  fill="none"
                                  stroke="#22c55e"
                                  strokeWidth="0.015"
                                />
                              </g>
                            );
                          })}
                        </svg>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {activeTab === "logs" && (
        <div className="bi-card overflow-hidden">
          <div className="bg-muted px-4 py-2 border-b border-border flex items-center gap-2">
            <Terminal className="w-4 h-4 text-muted-foreground" />
            <span className="text-xs font-medium">Prediction Logs & Ground-Truth Feedback ({project.predictionLogs.length})</span>
            {project.feedbacks && project.feedbacks.length > 0 && (
              <span className="ml-auto text-[13px] font-mono text-emerald-700 bg-emerald-50 border border-emerald-200 px-2 py-0.5 rounded">
                Live Feedback Accuracy:{" "}
                {(() => {
                  const evaluated = project.feedbacks.filter(f => f.isCorrect !== null && f.isCorrect !== undefined);
                  if (!evaluated.length) return "N/A";
                  const corr = evaluated.filter(f => f.isCorrect).length;
                  return `${((corr / evaluated.length) * 100).toFixed(1)}% (${corr}/${evaluated.length})`;
                })()}
              </span>
            )}
          </div>
          {project.predictionLogs.length === 0 ? (
            <div className="p-6 text-center text-xs text-muted-foreground">
              No prediction logs yet. Test your endpoint to generate logs.
            </div>
          ) : (
            <div className="divide-y divide-border max-h-96 overflow-y-auto">
              {project.predictionLogs.map(log => {
                const existingFb = (project.feedbacks || []).find(f => f.predictionLogId === log.id);
                return (
                  <div key={log.id} className="px-4 py-2.5 text-xs space-y-1.5">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="font-mono text-muted-foreground">{new Date(log.timestamp).toLocaleTimeString()}</span>
                      <span className={log.status === "success" ? "text-emerald-600" : "text-red-600"}>
                        {log.status}
                      </span>
                      <span className="font-mono text-muted-foreground">{log.latencyMs.toFixed(2)}ms</span>
                      <span className="font-mono ml-auto">Predicted: <strong>{String(log.output)}</strong></span>
                    </div>
                    <div className="flex items-center gap-2">
                      {existingFb ? (
                        <span className={`inline-flex items-center gap-1 text-[13px] px-2 py-0.5 rounded font-medium ${
                          existingFb.isCorrect ? "bg-emerald-100 text-emerald-700" : "bg-red-100 text-red-700"
                        }`}>
                          {existingFb.isCorrect ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                          Actual: {String(existingFb.actualValue)} ({existingFb.isCorrect ? "Match" : "Mismatch"})
                        </span>
                      ) : (
                        <>
                          <input
                            type="text"
                            value={feedbackDrafts[log.id] ?? ""}
                            onChange={e => setFeedbackDrafts(prev => ({ ...prev, [log.id]: e.target.value }))}
                            placeholder="Enter actual value..."
                            className="text-[13px] px-2 py-0.5 border border-border rounded w-40"
                          />
                          <button
                            disabled={submittingFbId === log.id || !(feedbackDrafts[log.id] ?? "").trim()}
                            onClick={async () => {
                              setSubmittingFbId(log.id);
                              try {
                                await submitFeedback(log.deploymentId, log.id, feedbackDrafts[log.id].trim());
                                toast.success("Ground-truth feedback recorded");
                              } catch (err: any) {
                                toast.error(`Feedback failed: ${err?.message || err}`);
                              } finally {
                                setSubmittingFbId(null);
                              }
                            }}
                            className="text-[13px] px-2 py-0.5 bg-primary text-primary-foreground rounded hover:bg-primary/90 disabled:opacity-40"
                          >
                            {submittingFbId === log.id ? "Saving…" : "Log Feedback"}
                          </button>
                        </>
                      )}
                    </div>
                    {log.errorMessage && (
                      <p className="text-[13px] text-red-500 mt-0.5">{log.errorMessage}</p>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {(activeTab === "batch" || activeTab === "shadow") && (
        <BatchShadowWorkbench
          mode={activeTab}
          project={project}
          isVisionModel={isVisionModel}
          backendDeps={backendDeps}
          onRefreshProject={refreshProjectDetail}
          onNavigateStage={s => navigateStage(s)}
        />
      )}

      {activeTab === "feature_store" && currentProjectId && (
        <FeatureStoreCard
          projectId={currentProjectId}
          datasets={(project.datasets || []).filter(d => (d.modality || "tabular") === "tabular")}
          activeDeployment={project.deployments.find(d => d.status === "active")}
          onDeploymentBound={refreshProjectDetail}
        />
      )}
    </div>
  );
}
