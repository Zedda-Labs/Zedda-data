"use client";

import { useState, Fragment } from "react";
import { useAutoSage } from "@/lib/store";
import { Brain, Loader2, Play, Trophy, TrendingUp, TrendingDown, ChevronDown, ChevronUp, Cpu, Image as ImageIcon, Zap, GitCompareArrows, Clock, Terminal, Code2, Copy } from "lucide-react";
import type { CustomTrainingConfig, ProblemType } from "@/lib/types";
import { cn } from "@/lib/utils";
import { toast } from "sonner";
import { RunComparisonDrawer } from "@/components/workspace/RunComparisonDrawer";
import { LowCodeEditor } from "@/components/workspace/LowCodeEditor";
import { generatePipelineSdkCode } from "@/lib/pipelineCodegen";
import {
  ResponsiveContainer, BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Cell, Legend,
} from "recharts";

export function TrainStage() {
  const {
    currentProjectId,
    projects,
    runAutoML,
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
  const [running, setRunning] = useState(false);
  const [expandedModel, setExpandedModel] = useState<string | null>(null);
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
    setRunning(true);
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
          setRunning(false);
          return;
        }
        let parsedCustomConfig: CustomTrainingConfig | undefined;
        if (showLowCode) {
          try {
            parsedCustomConfig = JSON.parse(lowCodeJson) as CustomTrainingConfig;
          } catch {
            toast.error("Invalid Low-Code JSON config");
            setRunning(false);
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
        toast.success("AutoML + Neural Network training complete");
      }
    } catch (e: any) {
      toast.error(`Training failed: ${e?.message || e}`);
    } finally {
      setRunning(false);
    }
  };

  const training = project.trainingRun;
  const allRuns = project.trainingRuns?.length
    ? project.trainingRuns
    : training
    ? [training]
    : [];

  return (
    <div className="space-y-6 max-w-6xl">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-lg font-semibold flex items-center gap-2">
            {isVision ? <ImageIcon className="w-5 h-5 text-indigo-600" /> : <Brain className="w-5 h-5 text-indigo-600" />}
            {isVision ? "Train PyTorch Computer Vision CNN" : "Train Models with AutoML & Deep Learning"}
          </h2>
          <p className="text-sm text-stone-500 mt-0.5">
            {isVision
              ? "Train ResNet-18, MobileNetV3, CompactCNN, or YOLO detector directly on your labeled image archive."
              : "Train Scikit-Learn, LightGBM, XGBoost, Optuna HPO, and PyTorch MLP pipelines with SHA-256 step caching."}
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

      {/* Config */}
      {isVision ? (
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
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Cpu className="w-3.5 h-3.5" />}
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
                        navigator.clipboard.writeText(generatePipelineSdkCode(project));
                        toast.success("Copied IDE Python harness!");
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
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {running ? "Training asynchronously in background…" : "Start AutoML + DL"}
          </button>
        </div>
      )}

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
              const bestM = r.models.find(m => m.isBest) || r.models[0];
              const isSelected = training?.id === r.id;
              return (
                <button
                  key={r.id}
                  onClick={() => selectActiveTrainingRun(r.id)}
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
                        {r.durationMs ? `${Math.round(r.durationMs)}ms` : `${((r.completedAt - r.startedAt) / 1000).toFixed(1)}s`}
                      </span>
                    )}
                  </div>
                  <p className="font-medium truncate mt-0.5">{bestM?.algorithm || r.problemType}</p>
                  <p className={cn("text-[10px] font-mono mt-0.5", isSelected ? "text-emerald-300" : "text-emerald-700")}>
                    score {(bestM?.testScore ?? 0).toFixed(4)}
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
        <TrainingResults training={training} expandedModel={expandedModel} setExpandedModel={setExpandedModel} />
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

function TrainingResults({ training, expandedModel, setExpandedModel }: any) {
  const primaryMetric = training.problemType === "classification" || training.problemType === "vision" ? "accuracy" :
                         training.problemType === "regression" ? "r2" : "silhouette";

  const modelsList = training.models || [];
  const sortedModels = [...modelsList].sort((a, b) =>
    ((b.metrics?.[primaryMetric]) || 0) - ((a.metrics?.[primaryMetric]) || 0)
  );

  const best = modelsList.find((m: any) => m.isBest || m.is_best) || sortedModels[0];
  const dlModel = modelsList.find((m: any) => Array.isArray(m.trainingHistory) && m.trainingHistory.length > 0);

  // bar chart data
  const chartData = sortedModels.filter((m: any) => m.status === "trained").map((m: any) => ({
    name: m.name.length > 20 ? m.name.substring(0, 18) + "…" : m.name,
    fullName: m.name,
    score: m.metrics[primaryMetric] || 0,
    isBest: m.isBest,
  }));

  return (
    <div className="space-y-4">
      {/* Summary banner */}
      <div className="border border-stone-200 rounded-md p-4 bg-stone-50 flex items-center gap-4">
        <Trophy className="w-6 h-6 text-amber-500" />
        <div>
          <p className="text-xs text-stone-500">Best Model</p>
          <p className="text-sm font-semibold">{best?.name || "—"}</p>
        </div>
        <div className="ml-auto flex gap-6 text-right">
          <div>
            <p className="text-[10px] text-stone-500 uppercase">{primaryMetric}</p>
            <p className="text-sm font-semibold tabular-nums">{best?.metrics[primaryMetric]?.toFixed(4) || "—"}</p>
          </div>
          <div>
            <p className="text-[10px] text-stone-500 uppercase">CV Score</p>
            <p className="text-sm font-semibold tabular-nums">{best?.cvScore.toFixed(4)} ± {best?.cvStd.toFixed(4)}</p>
          </div>
          <div>
            <p className="text-[10px] text-stone-500 uppercase">Fit Time</p>
            <p className="text-sm font-semibold tabular-nums">{(best?.fitTimeMs / 1000).toFixed(2)}s</p>
          </div>
          <div>
            <p className="text-[10px] text-stone-500 uppercase">Status</p>
            <p className="text-sm font-semibold">
              {best?.isOverfit ? <span className="text-amber-600">Overfit</span> :
               best?.isUnderfit ? <span className="text-amber-600">Underfit</span> :
               <span className="text-emerald-600">Well-fit</span>}
            </p>
          </div>
        </div>
      </div>

      {/* Leaderboard chart */}
      <div className="border border-stone-200 rounded-md p-4">
        <h3 className="text-xs font-medium mb-3">Model Comparison — {primaryMetric}</h3>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={chartData} layout="vertical">
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
            <YAxis type="category" dataKey="name" tick={{ fontSize: 10 }} width={140} />
            <Tooltip contentStyle={{ fontSize: 11 }} formatter={(v: any) => v.toFixed(4)} />
            <Bar dataKey="score" fill="#1f2937">
              {chartData.map((d: any, i: number) => (
                <Cell key={i} fill={d.isBest ? "#059669" : "#9ca3af"} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Model table */}
      <div className="border border-stone-200 rounded-md overflow-hidden">
        <div className="bg-stone-50 px-4 py-2 border-b border-stone-200 flex items-center gap-2">
          <Brain className="w-4 h-4 text-stone-500" />
          <span className="text-xs font-medium">Leaderboard ({training.models.length} models)</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-stone-200 text-stone-500 text-left">
                <th className="px-3 py-2 font-medium">Model</th>
                <th className="px-3 py-2 font-medium text-right">{primaryMetric}</th>
                {training.problemType === "classification" && (
                  <>
                    <th className="px-3 py-2 font-medium text-right">Precision</th>
                    <th className="px-3 py-2 font-medium text-right">Recall</th>
                    <th className="px-3 py-2 font-medium text-right">F1</th>
                    {sortedModels.some((m: any) => m.metrics.roc_auc) && (
                      <th className="px-3 py-2 font-medium text-right">ROC-AUC</th>
                    )}
                  </>
                )}
                {training.problemType === "regression" && (
                  <>
                    <th className="px-3 py-2 font-medium text-right">RMSE</th>
                    <th className="px-3 py-2 font-medium text-right">MAE</th>
                  </>
                )}
                {training.problemType === "clustering" && (
                  <th className="px-3 py-2 font-medium text-right">Inertia</th>
                )}
                <th className="px-3 py-2 font-medium text-right">Train</th>
                <th className="px-3 py-2 font-medium text-right">Test</th>
                <th className="px-3 py-2 font-medium">CV</th>
                <th className="px-3 py-2 font-medium">Status</th>
                <th className="px-3 py-2 font-medium"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-100">
              {sortedModels.map((m: any) => (
                <Fragment key={m.id}>
                  <tr className={cn("hover:bg-stone-50", m.isBest && "bg-emerald-50/50")}>
                    <td className="px-3 py-2">
                      <div className="flex items-center gap-1.5">
                        {m.isBest && <Trophy className="w-3 h-3 text-amber-500" />}
                        <span className="font-medium">{m.name}</span>
                        {m.framework && (
                          <span className={cn(
                            "text-[9px] px-1.5 py-0.5 rounded font-mono uppercase",
                            m.framework === "pytorch" ? "bg-indigo-100 text-indigo-700" : "bg-stone-100 text-stone-500"
                          )}>
                            {m.framework}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums font-medium">
                      {m.metrics[primaryMetric]?.toFixed(4) ?? "—"}
                    </td>
                    {training.problemType === "classification" && (
                      <>
                        <td className="px-3 py-2 text-right tabular-nums">{m.metrics.precision?.toFixed(4) ?? "—"}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{m.metrics.recall?.toFixed(4) ?? "—"}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{m.metrics.f1?.toFixed(4) ?? "—"}</td>
                        {sortedModels.some((mm: any) => mm.metrics.roc_auc) && (
                          <td className="px-3 py-2 text-right tabular-nums">{m.metrics.roc_auc?.toFixed(4) ?? "—"}</td>
                        )}
                      </>
                    )}
                    {training.problemType === "regression" && (
                      <>
                        <td className="px-3 py-2 text-right tabular-nums">{m.metrics.rmse?.toFixed(4) ?? "—"}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{m.metrics.mae?.toFixed(4) ?? "—"}</td>
                      </>
                    )}
                    {training.problemType === "clustering" && (
                      <td className="px-3 py-2 text-right tabular-nums">{m.metrics.inertia?.toFixed(2) ?? "—"}</td>
                    )}
                    <td className="px-3 py-2 text-right tabular-nums">{m.trainScore?.toFixed(4) ?? "—"}</td>
                    <td className="px-3 py-2 text-right tabular-nums">{m.testScore?.toFixed(4) ?? "—"}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-stone-500">{m.cvScore?.toFixed(4)} ± {m.cvStd?.toFixed(4)}</td>
                    <td className="px-3 py-2">
                      {m.status === "failed" ? (
                        <span className="text-[10px] px-1.5 py-0.5 bg-red-100 text-red-700 rounded">failed</span>
                      ) : m.isOverfit ? (
                        <span className="text-[10px] px-1.5 py-0.5 bg-amber-100 text-amber-700 rounded flex items-center gap-0.5 w-fit">
                          <TrendingDown className="w-2.5 h-2.5" /> overfit
                        </span>
                      ) : m.isUnderfit ? (
                        <span className="text-[10px] px-1.5 py-0.5 bg-amber-100 text-amber-700 rounded flex items-center gap-0.5 w-fit">
                          <TrendingUp className="w-2.5 h-2.5" /> underfit
                        </span>
                      ) : (
                        <span className="text-[10px] px-1.5 py-0.5 bg-emerald-100 text-emerald-700 rounded">ok</span>
                      )}
                    </td>
                    <td className="px-3 py-2">
                      <button
                        onClick={() => setExpandedModel(expandedModel === m.id ? null : m.id)}
                        className="text-stone-400 hover:text-stone-700"
                      >
                        {expandedModel === m.id ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                      </button>
                    </td>
                  </tr>
                  {expandedModel === m.id && (
                    <tr>
                      <td colSpan={12} className="px-4 py-3 bg-stone-50 border-t border-stone-100">
                        <div className="space-y-2">
                          <div>
                            <p className="text-[10px] text-stone-500 uppercase mb-1">Algorithm Parameters</p>
                            <pre className="text-[10px] font-mono bg-white p-2 border border-stone-200 rounded overflow-x-auto max-h-32">
                              {JSON.stringify(m.optunaParams || m.params, null, 2)}
                            </pre>
                          </div>
                          {m.mlflowRunId && (
                            <div className="text-[10px] font-mono text-indigo-700 bg-indigo-50 border border-indigo-200 px-2 py-1 rounded inline-block">
                              MLflow Run ID: {m.mlflowRunId}
                            </div>
                          )}
                          <div>
                            <p className="text-[10px] text-stone-500 uppercase mb-1">All Metrics</p>
                            <div className="flex flex-wrap gap-2">
                              {Object.entries(m.metrics).map(([k, v]: any) => (
                                <span key={k} className="text-[10px] font-mono px-2 py-0.5 bg-white border border-stone-200 rounded">
                                  {k}: {typeof v === "number" ? v.toFixed(4) : v}
                                </span>
                              ))}
                            </div>
                          </div>
                          {m.error && (
                            <div className="text-[10px] text-red-600 font-mono bg-red-50 p-2 rounded">{m.error}</div>
                          )}
                        </div>
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Neural Network / CNN Per-Epoch Learning Curve */}
      {dlModel && Array.isArray(dlModel.trainingHistory) && dlModel.trainingHistory.length > 0 && (
        <div className="bi-card p-4 space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold flex items-center gap-1.5">
              <Cpu className="w-4 h-4 text-indigo-600" />
              Deep Learning Training Curve — {dlModel.name}
            </h3>
            <span className="text-[11px] text-stone-500 font-mono">
              {dlModel.trainingHistory.length} epochs (PyTorch CPU)
            </span>
          </div>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={dlModel.trainingHistory}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="epoch" tick={{ fontSize: 10 }} />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#4f46e5" strokeWidth={2} dot={false} />
              {dlModel.trainingHistory.some((h: any) => h.val_loss !== undefined) && (
                <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#f59e0b" strokeWidth={2} dot={false} />
              )}
              {dlModel.trainingHistory.some((h: any) => h.val_metric !== undefined) && (
                <Line type="monotone" dataKey="val_metric" name="Val Metric" stroke="#059669" strokeWidth={2} dot={false} />
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Training config summary */}
      <div className="border border-stone-200 rounded-md p-3">
        <p className="text-[10px] text-stone-500 uppercase mb-1">Training Configuration</p>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
          <div><span className="text-stone-500">Target:</span> <span className="font-mono">{training.targetColumn}</span></div>
          <div><span className="text-stone-500">Problem:</span> <span className="font-mono">{training.problemType}</span></div>
          <div><span className="text-stone-500">Features:</span> <span className="font-mono">{training.featureColumns.length}</span></div>
          <div><span className="text-stone-500">Test size:</span> <span className="font-mono">{(training.testSize * 100).toFixed(0)}%</span></div>
          <div><span className="text-stone-500">CV folds:</span> <span className="font-mono">{training.cvFolds}</span></div>
          <div><span className="text-stone-500">Total time:</span> <span className="font-mono">{((training.completedAt - training.startedAt) / 1000).toFixed(2)}s</span></div>
        </div>
      </div>
    </div>
  );
}
