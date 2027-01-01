"use client";

import { useEffect, useState } from "react";
import { useAutoSage } from "@/lib/store";
import { Brain, Loader2, Play, Cpu, Image as ImageIcon, Zap, GitCompareArrows, Clock, Terminal, Code2, Copy } from "lucide-react";
import type { CustomTrainingConfig, ProblemType, TrainingJobStatus } from "@/lib/types";
import { cn, copyToClipboard } from "@/lib/utils";
import { toast } from "sonner";
import { RunComparisonDrawer } from "@/components/workspace/RunComparisonDrawer";
import { LowCodeEditor } from "@/components/workspace/LowCodeEditor";
import { generatePipelineSdkCode } from "@/lib/pipelineCodegen";
import { ModelResults } from "@/components/workspace/ModelResults";
import { Button } from "@/components/ui/button";
import { getTrainingRun } from "@/lib/api";
import { displayScore, durationLabel, modelMetric, recommendedModel, runDuration, runMetric } from "@/lib/model-evaluation";

export function TrainStage() {
  const {
    currentProjectId,
    projects,
    runAutoML,
    trainingJobs,
    refreshProjectDetail,
    runExplainability,
    runVisionTraining,
    selectActiveTrainingRun,
    registerModelVersion,
    navigateStage,
  } = useAutoSage();
  const project = projects.find(p => p.id === currentProjectId);

  const [targetCol, setTargetCol] = useState<string>("");
  const [problemTypeOverride, setProblemTypeOverride] = useState<ProblemType | null>(null);
  const [testSize, setTestSize] = useState(0.2);
  const [cvFolds, setCvFolds] = useState(5);
  const [includeNN, setIncludeNN] = useState(true);
  const [dlEpochs, setDlEpochs] = useState(20);
  const [visionEpochs, setVisionEpochs] = useState(10);
  const [visionSize, setVisionSize] = useState(48);
  const [visionArch, setVisionArch] = useState<"compact_cnn" | "resnet18" | "mobilenet_v3_small" | "yolo_detector">("compact_cnn");
  const [enableOptuna, setEnableOptuna] = useState(false);
  const [optunaTrials, setOptunaTrials] = useState(6);
  const [forceRun, setForceRun] = useState(false);
  const [launching, setLaunching] = useState(false);
  const [configure, setConfigure] = useState<boolean>();
  const [recoveredJob, setRecoveredJob] = useState<TrainingJobStatus>();
  const tracked = project ? trainingJobs[project.id] : undefined;
  const persistedJob = project?.trainingRuns?.find(run => run.status === "queued" || run.status === "running");
  const needsRecovery = tracked?.status === "unavailable" || !tracked;
  const recoveryId = needsRecovery ? tracked?.runId ?? persistedJob?.id : undefined;
  const job = recoveredJob?.runId && recoveredJob.runId === recoveryId ? recoveredJob : tracked ??
    (persistedJob ? { status: persistedJob.status as "queued" | "running", runId: persistedJob.id } : undefined);
  const running = launching || job?.status === "submitting" || job?.status === "queued" || job?.status === "running";

  useEffect(() => {
    if (!recoveryId || !currentProjectId) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    async function recover() {
      try {
        const result = await getTrainingRun(recoveryId!);
        if (stopped) return;
        const status = result.status;
        if (status === "queued" || status === "running" || status === "completed" || status === "failed") {
          setRecoveredJob({ runId: recoveryId, status, error: result.error || undefined });
          if (status === "queued" || status === "running") timer = setTimeout(recover, 2000);
          else await refreshProjectDetail(currentProjectId!);
        } else setRecoveredJob({ runId: recoveryId, status: "unavailable" });
      } catch {
        if (!stopped) {
          setRecoveredJob({ runId: recoveryId, status: "unavailable" });
          timer = setTimeout(recover, 5000);
        }
      }
    }
    void recover();
    return () => { stopped = true; clearTimeout(timer); };
  }, [recoveryId, currentProjectId, refreshProjectDetail]);
  const [compareOpen, setCompareOpen] = useState(false);
  const [showEnv, setShowEnv] = useState(false);
  const [showLowCode, setShowLowCode] = useState(false);
  const [showIdeModal, setShowIdeModal] = useState(false);
  const [lowCodeJson, setLowCodeJson] = useState<string>(
    JSON.stringify(
      {
        mlp_hidden_dims: [128, 64],
        mlp_dropout: 0.15,
        mlp_learning_rate: 0.003,
        class_weight_balanced: false,
        decision_threshold: 0.5,
        lgbm_params: { n_estimators: 40, learning_rate: 0.08, max_depth: 5 },
      },
      null,
      2
    )
  );

  const profile = project?.profile;
  const isVision = project?.source?.modality === "vision";

  if (!project || (!profile && !isVision)) {
    return <div className="text-sm text-stone-500">Upload or profile a dataset first.</div>;
  }

  const columns = profile?.columns || [];
  const targetCandidates = columns.filter(c =>
    (c.type === "integer" || c.type === "float" || c.type === "boolean" || c.type === "categorical") &&
    c.role !== "id" && !c.isConstant
  );

  const activeTargetCol =
    targetCol && columns.some(c => c.name === targetCol)
      ? targetCol
      : (profile?.detectedTargetColumn || targetCandidates[0]?.name || "");
  const problemType: ProblemType =
    problemTypeOverride || (profile?.detectedProblemType as ProblemType) || "classification";

  const handleTrain = async () => {
    if (running) return;
    setLaunching(true);
    try {
      if (isVision) {
        const isDet = project?.source?.metadata?.taskType === "object_detection" || visionArch === "yolo_detector";
        await runVisionTraining({
          epochs: visionEpochs,
          imageSize: isDet ? Math.max(64, visionSize) : visionSize,
          learningRate: 0.003,
          testSize,
          architecture: isDet ? "yolo_detector" : visionArch,
          pretrained: true,
          taskType: isDet ? "object_detection" : "classification",
        });
        toast.success(isDet ? "YOLO Object Detection training complete" : "PyTorch Vision training complete");
      } else {
        if (problemType !== "clustering" && !activeTargetCol) {
          toast.error("Select a target column");
          setLaunching(false);
          return;
        }
        let parsedCustomConfig: CustomTrainingConfig | undefined;
        if (showLowCode) {
          try {
            parsedCustomConfig = JSON.parse(lowCodeJson) as CustomTrainingConfig;
          } catch {
            toast.error("Invalid Low-Code JSON config");
            setLaunching(false);
            return;
          }
        }
        await runAutoML(
          problemType === "clustering" ? "" : activeTargetCol,
          problemType,
          testSize,
          cvFolds,
          {
            includeNeuralNetwork: includeNN,
            dlEpochs,
            force: forceRun,
            enableOptuna,
            optunaTrials,
            customConfig: parsedCustomConfig,
          }
        );
        toast.success("Training run completed");
      }
    } catch (e: any) {
      toast.error(`Training failed: ${e?.message || e}`);
    } finally {
      setLaunching(false);
    }
  };

  const training = project.trainingRun;
  const allRuns = project.trainingRuns?.length
    ? project.trainingRuns
    : training
    ? [training]
    : [];

  const configOpen = configure ?? !training?.models.length;

  return (
    <div className="mx-auto w-full min-w-0 max-w-[1440px] space-y-4">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-lg font-semibold flex items-center gap-2">
            {isVision ? <ImageIcon className="w-5 h-5 text-indigo-600" /> : <Brain className="w-5 h-5 text-indigo-600" />}
            {isVision ? "Computer vision training" : "Model training"}
          </h2>
          <p className="text-sm text-stone-500 mt-0.5">
            {isVision
              ? "Configure a vision model and review results from the validation images."
              : "Train models, compare measured results and review candidates for deployment."}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {allRuns.length >= 2 && (
            <button
              onClick={() => setCompareOpen(true)}
              className="text-xs px-3 py-1.5 border border-indigo-200 bg-indigo-50 text-indigo-700 rounded hover:bg-indigo-100 flex items-center gap-1.5 font-medium"
            >
              <GitCompareArrows className="w-3.5 h-3.5" />
              Compare Runs ({allRuns.length})
            </button>
          )}
          {training && (
            <button
              onClick={() => navigateStage(isVision ? "deploy" : "interpret")}
              className="text-xs px-3 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800 flex items-center gap-1.5"
            >
              {isVision ? "Continue to Deploy →" : "Continue to Interpret →"}
            </button>
          )}
        </div>
      </div>

      {job && (
        <div role={job.status === "failed" ? "alert" : "status"} className="bi-card flex items-start gap-3 p-3.5 text-sm">
          {running && <Loader2 aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-primary motion-safe:animate-spin" />}
          <div className="min-w-0">
            <p className="font-semibold">{{
              submitting: "Submitting training job", queued: "Queued", running: "Training in progress",
              completed: "Training completed", failed: "Training failed", unavailable: "Training status unavailable",
            }[job.status]}</p>
            {job.error && <p className="mt-0.5 break-words text-xs text-muted-foreground">{job.error}</p>}
            {job.status === "queued" && <p className="mt-0.5 text-xs text-muted-foreground">Waiting for a training worker.</p>}
            {job.status === "running" && <p className="mt-0.5 text-xs text-muted-foreground">The server is fitting models. Results appear when the run completes.</p>}
          </div>
        </div>
      )}

      <Button type="button" variant="outline" size="sm" aria-expanded={configOpen} onClick={() => setConfigure(!configOpen)}>
        {configOpen ? "Hide training configuration" : "Configure training"}
      </Button>
      {configOpen && (isVision ? (
        <div className="bi-card p-4 space-y-3">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
            <div>
              <label className="text-[10px] text-stone-500 uppercase tracking-wider">Architecture</label>
              <select
                value={project?.source?.metadata?.taskType === "object_detection" ? "yolo_detector" : visionArch}
                onChange={e => setVisionArch(e.target.value as any)}
                className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5 bg-white font-mono"
              >
                <option value="compact_cnn">CompactVisionCNN (Fast CPU)</option>
                <option value="resnet18">ResNet-18 (Transfer Learning)</option>
                <option value="mobilenet_v3_small">MobileNetV3-Small (Edge)</option>
                <option value="yolo_detector">YOLO Grid Object Detector</option>
              </select>
            </div>
            <div>
              <label className="text-[10px] text-stone-500 uppercase tracking-wider">Epochs</label>
              <input
                type="number"
                min={3}
                max={40}
                value={visionEpochs}
                onChange={e => setVisionEpochs(parseInt(e.target.value) || 10)}
                className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5"
              />
            </div>
            <div>
              <label className="text-[10px] text-stone-500 uppercase tracking-wider">Input Resolution</label>
              <select
                value={visionSize}
                onChange={e => setVisionSize(Number(e.target.value))}
                className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5 bg-white"
              >
                <option value={48}>48 × 48 px (Fast CPU)</option>
                <option value={64}>64 × 64 px (Detailed)</option>
              </select>
            </div>
            <div>
              <label className="text-[10px] text-stone-500 uppercase tracking-wider">Validation split ({(testSize * 100).toFixed(0)}%)</label>
              <input
                type="range"
                min={0.1}
                max={0.4}
                step={0.05}
                value={testSize}
                onChange={e => setTestSize(parseFloat(e.target.value))}
                className="w-full mt-2"
              />
            </div>
          </div>

          <button
            onClick={handleTrain}
            disabled={running}
            className="text-xs px-3 py-1.5 bg-indigo-600 text-white rounded hover:bg-indigo-700 flex items-center gap-1.5 disabled:opacity-50"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" /> : <Cpu className="w-3.5 h-3.5" />}
            {running ? "Training PyTorch CNN…" : "Train Vision CNN"}
          </button>
        </div>
      ) : (
        <div className="bi-card p-4 space-y-3">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
            <div>
              <label className="text-[10px] text-stone-500 uppercase tracking-wider">Target column</label>
              <select
                value={problemType === "clustering" ? "" : activeTargetCol}
                onChange={e => setTargetCol(e.target.value)}
                disabled={problemType === "clustering"}
                className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5 disabled:bg-stone-100 disabled:text-stone-400"
              >
                {problemType === "clustering" ? (
                  <option value="">Not required (unsupervised)</option>
                ) : (
                  targetCandidates.map((c: any) => (
                    <option key={c.name} value={c.name}>{c.name} ({c.type}, {c.uniqueCount} unique)</option>
                  ))
                )}
              </select>
            </div>
            <div>
              <label className="text-[10px] text-stone-500 uppercase tracking-wider">Problem type</label>
              <select
                value={problemType}
                onChange={e => setProblemTypeOverride(e.target.value as ProblemType)}
                className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5"
              >
                <option value="classification">Classification</option>
                <option value="regression">Regression</option>
                <option value="clustering">Clustering (unsupervised)</option>
              </select>
            </div>
            <div>
              <label className="text-[10px] text-stone-500 uppercase tracking-wider">Test size ({(testSize * 100).toFixed(0)}%)</label>
              <input
                type="range"
                min={0.1}
                max={0.4}
                step={0.05}
                value={testSize}
                onChange={e => setTestSize(parseFloat(e.target.value))}
                className="w-full mt-2"
              />
            </div>
            <div>
              <label className="text-[10px] text-stone-500 uppercase tracking-wider">CV folds</label>
              <input
                type="number"
                min={2}
                max={10}
                value={cvFolds}
                onChange={e => setCvFolds(parseInt(e.target.value) || 5)}
                className="w-full text-xs px-2 py-1 border border-stone-300 rounded mt-0.5"
              />
            </div>
          </div>

          {problemType !== "clustering" && (
            <div className="space-y-3 pt-2 border-t border-stone-100">
              <div className="flex flex-wrap items-center gap-4 text-xs">
                <label className="flex items-center gap-2 cursor-pointer text-stone-700">
                  <input
                    type="checkbox"
                    checked={includeNN}
                    onChange={e => setIncludeNN(e.target.checked)}
                    className="rounded border-stone-300"
                  />
                  <Cpu className="w-3.5 h-3.5 text-indigo-600" />
                  <span>Include PyTorch Neural Network (Tabular MLP)</span>
                </label>
                {includeNN && (
                  <div className="flex items-center gap-1.5">
                    <span className="text-[11px] text-stone-500">DL Epochs:</span>
                    <input
                      type="number"
                      min={5}
                      max={60}
                      value={dlEpochs}
                      onChange={e => setDlEpochs(parseInt(e.target.value) || 20)}
                      className="w-16 text-xs px-2 py-0.5 border border-stone-300 rounded"
                    />
                  </div>
                )}
                <label className="flex items-center gap-2 cursor-pointer text-stone-700 border-l border-stone-200 pl-4">
                  <input
                    type="checkbox"
                    checked={enableOptuna}
                    onChange={e => setEnableOptuna(e.target.checked)}
                    className="rounded border-stone-300"
                  />
                  <span>Optuna Bayesian HPO (LightGBM / XGBoost / MLP)</span>
                </label>
                {enableOptuna && (
                  <div className="flex items-center gap-1.5">
                    <span className="text-[11px] text-stone-500">Trials:</span>
                    <input
                      type="number"
                      min={3}
                      max={30}
                      value={optunaTrials}
                      onChange={e => setOptunaTrials(parseInt(e.target.value) || 6)}
                      className="w-16 text-xs px-2 py-0.5 border border-stone-300 rounded"
                    />
                  </div>
                )}
                <label className="flex items-center gap-1.5 cursor-pointer text-stone-600 border-l border-stone-200 pl-4">
                  <input
                    type="checkbox"
                    checked={forceRun}
                    onChange={e => setForceRun(e.target.checked)}
                    className="rounded border-stone-300"
                  />
                  <Zap className="w-3 h-3 text-amber-500" />
                  <span>Force Re-run (bypass SHA-256 cache)</span>
                </label>
                <button
                  type="button"
                  onClick={() => setShowLowCode(s => !s)}
                  className="ml-auto text-[11px] px-2.5 py-1 border border-indigo-200 bg-indigo-50 text-indigo-700 rounded hover:bg-indigo-100 flex items-center gap-1"
                >
                  <Code2 className="w-3 h-3" /> {showLowCode ? "Hide Low-Code Tuning" : "Low-Code Tuning (Monaco)"}
                </button>
                <button
                  type="button"
                  onClick={() => setShowIdeModal(s => !s)}
                  className="text-[11px] px-2.5 py-1 border border-stone-300 rounded hover:bg-stone-100 text-stone-700 flex items-center gap-1"
                >
                  <Terminal className="w-3 h-3" /> Eject to IDE
                </button>
              </div>

              {showLowCode && (
                <div className="space-y-1.5 p-3 rounded border border-indigo-200 bg-indigo-50/30">
                  <div className="flex items-center justify-between text-[11px] text-indigo-900">
                    <span className="font-semibold">Bounded Low-Code Tuning Overrides (PyTorch MLP, LightGBM/XGBoost, Class Weight & Threshold)</span>
                    <span className="font-mono text-[10px] text-indigo-600">Applied safely without arbitrary exec()</span>
                  </div>
                  <LowCodeEditor value={lowCodeJson} onChange={setLowCodeJson} language="json" height={155} />
                </div>
              )}

              {showIdeModal && (
                <div className="space-y-2 p-3 rounded border border-stone-300 bg-stone-50">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-stone-800">Local IDE / Colab Custom Pipeline Harness (`@pipeline` + `SDKRun`)</span>
                    <button
                      type="button"
                      onClick={() => {
                        void copyToClipboard(generatePipelineSdkCode(project), "Copied IDE Python harness!");
                      }}
                      className="text-[11px] px-2 py-0.5 border border-stone-300 bg-white rounded hover:bg-stone-100 flex items-center gap-1"
                    >
                      <Copy className="w-3 h-3" /> Copy Script
                    </button>
                  </div>
                  <LowCodeEditor value={generatePipelineSdkCode(project)} language="python" height={210} readOnly />
                </div>
              )}
            </div>
          )}

          <button
            onClick={handleTrain}
            disabled={running || (problemType !== "clustering" && !activeTargetCol)}
            className="text-xs px-3 py-1.5 bg-stone-900 text-white rounded hover:bg-stone-800 flex items-center gap-1.5 disabled:opacity-50"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {running ? "Training asynchronously in background…" : "Start AutoML + DL"}
          </button>
        </div>
      ))}

      {/* Multi-Run History Switcher (ClearML-style) */}
      {allRuns.length > 0 && (
        <div className="bi-card p-3.5 space-y-2.5">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <span className="text-xs font-semibold text-stone-800 flex items-center gap-1.5">
              <Clock className="w-3.5 h-3.5 text-indigo-600" />
              Experiment Runs History ({allRuns.length})
            </span>
            <div className="flex items-center gap-2">
              {training?.envSnapshot && Object.keys(training.envSnapshot).length > 0 && (
                <button
                  onClick={() => setShowEnv(v => !v)}
                  className="text-[11px] font-mono px-2 py-0.5 border border-stone-200 rounded bg-white hover:bg-stone-50 flex items-center gap-1 text-stone-600"
                >
                  <Terminal className="w-3 h-3" />
                  {showEnv ? "Hide Env" : "Env Snapshot"}
                </button>
              )}
              {allRuns.length >= 2 && (
                <button
                  onClick={() => setCompareOpen(true)}
                  className="text-[11px] font-medium px-2.5 py-0.5 rounded bg-indigo-600 text-white hover:bg-indigo-700"
                >
                  Side-by-Side Diff →
                </button>
              )}
            </div>
          </div>

          <div className="flex gap-2 overflow-x-auto pb-1">
            {allRuns.map((r, idx) => {
              const runNum = allRuns.length - idx;
              const bestM = recommendedModel(r);
              const isSelected = training?.id === r.id;
              return (
                <button
                  key={r.id}
                  onClick={() => selectActiveTrainingRun(r.id)}
                  aria-pressed={isSelected}
                  className={cn(
                    "shrink-0 text-left border rounded-md px-3 py-2 text-xs transition min-w-[190px]",
                    isSelected
                      ? "border-stone-900 bg-stone-900 text-white shadow-xs"
                      : "border-stone-200 bg-white hover:border-stone-400 text-stone-800"
                  )}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[10px] font-semibold">Run #{runNum}</span>
                    {r.cacheHit ? (
                      <span className="text-[9px] font-mono px-1.5 py-0.2 rounded bg-amber-400/20 text-amber-500 flex items-center gap-0.5">
                        <Zap className="w-2.5 h-2.5" /> cached
                      </span>
                    ) : (
                      <span className={cn("text-[9px] font-mono", isSelected ? "text-stone-300" : "text-stone-400")}>
                        {durationLabel(runDuration(r))}
                      </span>
                    )}
                  </div>
                  <p className="font-medium truncate mt-0.5">{bestM?.algorithm || r.problemType}</p>
                  <p className={cn("text-[10px] font-mono mt-0.5", isSelected ? "text-emerald-300" : "text-emerald-700")}>
                    {displayScore(modelMetric(bestM, runMetric(r)))}
                    {r.mlflowRunId ? " • MLflow ✓" : ""}
                  </p>
                </button>
              );
            })}
          </div>

          {showEnv && training?.envSnapshot && (
            <div className="bg-stone-50 border border-stone-200 rounded p-2.5 flex flex-wrap gap-2 text-[10px] font-mono text-stone-700">
              {Object.entries(training.envSnapshot).map(([k, v]) => (
                <span key={k} className="bg-white border border-stone-200 px-2 py-0.5 rounded">
                  {k}: {String(v)}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Results */}
      {training && (
        <ModelResults key={training.id} project={project} run={training}
          onExplain={model => runExplainability(model.id, model.modelKey, training.problemType)}
          onOpenRegistry={() => navigateStage("evolve")} onOpenDeploy={() => navigateStage("deploy")} />
      )}

      {compareOpen && allRuns.length >= 2 && (
        <RunComparisonDrawer
          runs={allRuns}
          onClose={() => setCompareOpen(false)}
          onRegisterWinner={async (artifactId, note) => {
            await registerModelVersion(artifactId, `${project.name} Classifier`, "staging", note);
            toast.success("Registered winning model to Staging Registry ✓");
            setCompareOpen(false);
          }}
        />
      )}
    </div>
  );
}
