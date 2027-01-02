// AutoSage Zustand Store
// Central state management for the entire AutoSage workspace.
// Backend compute is now delegated to the FastAPI core-engine service.

import { create } from "zustand";
import * as api from "./api";
import type {
  Project,
  Stage,
  StageId,
  DataSource,
  SourceFormat,
  DatasetProfile,
  CleaningResult,
  CleaningStep,
  FeatureStep,
  ProblemType,
  TrainingRun,
  CustomTrainingConfig,
  ExplainabilityResult,
  Deployment,
  DriftReport,
  PredictionLog,
  AgentInsight,
  SystemLog,
  ChatMessage,
  User,
  Organization,
  BIDashboardConfig,
  BIReportLayout,
  TrainingJobStatus,
} from "./types";
import { finiteScore } from "./model-evaluation";
import * as db from "./db";
import { generateAllInsights, answerQuestion } from "./agent";
import { toast } from "sonner";

// ============================================================
// HELPERS
// ============================================================

const STAGE_ORDER: StageId[] = [
  "source", "profile", "refine", "compose", "discover", "train", "interpret", "deploy", "monitor", "evolve"
];

const STAGE_NAMES: Record<StageId, string> = {
  source: "Source",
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

function createInitialStages(): Stage[] {
  return STAGE_ORDER.map((id, idx) => ({
    id,
    name: STAGE_NAMES[id],
    description: stageDescription(id),
    status: idx === 0 ? "active" : "pending",
  }));
}

function stageDescription(id: StageId): string {
  const map: Record<StageId, string> = {
    source: "Connect or upload your dataset",
    profile: "Auto-detect schema, types, and quality",
    refine: "Clean and validate data with reversible steps",
    compose: "Engineer features automatically",
    discover: "EDA, correlations, distributions",
    train: "Run AutoML across multiple algorithms",
    interpret: "SHAP, feature importance, ROC/PR curves",
    deploy: "Generate REST endpoints and SDKs",
    monitor: "Detect data and concept drift",
    evolve: "Retrain and improve over time",
  };
  return map[id];
}

function uid(prefix = "id"): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function now(): number {
  return Date.now();
}

function resolveDatasetId(
  project: Project | undefined,
  backendDatasetIds: Record<string, string>
): string | undefined {
  if (!project) return undefined;
  return backendDatasetIds[project.id] || project.activeDatasetId || project.source?.id;
}

function mapSourceFormat(fmt?: string | null): SourceFormat {
  const lower = (fmt || "").toLowerCase();
  if (lower === "excel" || lower === "xlsx" || lower === "xls") return "excel";
  if (lower === "parquet") return "parquet";
  if (lower === "json" || lower === "jsonl") return "json";
  if (lower === "sqlite") return "sqlite";
  if (lower === "image_zip" || lower === "zip") return "image_zip";
  return "csv";
}

function toTs(iso?: string | null): number {
  if (!iso) return now();
  const parsed = new Date(iso).getTime();
  return Number.isFinite(parsed) ? parsed : now();
}

function computeLatencyPercentiles(latencies: number[]): { p50: number; p95: number; p99: number } {
  if (!latencies || latencies.length === 0) return { p50: 0, p95: 0, p99: 0 };
  const sorted = [...latencies].sort((a, b) => a - b);
  const pick = (pct: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil((pct / 100) * sorted.length) - 1))];
  return {
    p50: Number(pick(50).toFixed(2)),
    p95: Number(pick(95).toFixed(2)),
    p99: Number(pick(99).toFixed(2)),
  };
}

function mapBackendDriftReport(r: any, defaultBaselineRows = 0): DriftReport {
  const details = Array.isArray(r.featureDetails) && r.featureDetails.length > 0
    ? r.featureDetails.map((d: any) => ({
        feature: d.feature,
        psi: Number(d.psi) || 0,
        ksStat: Number(d.ksStat) || 0,
        ksPValue: d.ksPValue != null ? Number(d.ksPValue) : 1,
        driftLevel: (d.driftLevel || "none") as DriftReport["featureDrift"][number]["driftLevel"],
      }))
    : Object.entries(r.featurePsi || {}).map(([feature, psi]) => {
        const psiVal = Number(psi) || 0;
        const lvl = psiVal >= 0.25 ? "high" : psiVal >= 0.2 ? "medium" : psiVal >= 0.1 ? "low" : "none";
        return { feature, psi: psiVal, ksStat: 0, ksPValue: 1, driftLevel: lvl as DriftReport["featureDrift"][number]["driftLevel"] };
      });

  const pred = r.predictionDrift || {};
  const score = Number(r.overallDriftScore) || 0;
  return {
    id: r.id || uid("drift"),
    deploymentId: r.deploymentId,
    generatedAt: r.createdAt ? toTs(r.createdAt) : now(),
    baselineRowCount: r.baselineRowCount ?? defaultBaselineRows,
    currentRowCount: r.totalPredictionsAnalyzed ?? r.currentRowCount ?? 0,
    featureDrift: details,
    predictionDrift: {
      psi: Number(pred.psi) || score,
      driftLevel: (pred.driftLevel || r.driftLevel || "none") as DriftReport["predictionDrift"]["driftLevel"],
      distributionShift: Number(pred.distributionShift ?? pred.psi ?? score) || 0,
    },
    overallDriftScore: score,
    driftDetected: score >= 0.1,
    retrainingRecommended: r.driftLevel === "high" || r.driftLevel === "medium" || score >= 0.2,
    recommendation: r.recommendation || "",
  };
}

async function trackTraining(
  submit: () => Promise<any>,
  report: (update: TrainingJobStatus) => void,
) {
  let last: TrainingJobStatus = { status: "submitting" };
  report(last);
  try {
    let run = await submit();
    const deadline = Date.now() + 10 * 60 * 1000;
    while (run?.status === "queued" || run?.status === "running") {
      const update = { runId: String(run.id), status: run.status as "queued" | "running" };
      if (last.status !== update.status || last.runId !== update.runId) report(update);
      last = update;
      if (Date.now() > deadline) throw new Error("Stopped waiting for training. Check the run status before starting another job.");
      await new Promise(resolve => setTimeout(resolve, 800));
      run = await api.getTrainingRun(run.id);
    }
    if (run?.status === "failed") {
      last = { runId: run.id, status: "failed", error: run.error || "Training failed on the server." };
      report(last);
      throw new Error(last.error);
    }
    if (!run?.id || (run.status != null && run.status !== "completed")) {
      throw new Error("The server did not confirm completion.");
    }
    report({ runId: run.id, status: "completed" });
    return run;
  } catch (error) {
    if (last.status !== "failed") {
      report({ runId: last.runId, status: "unavailable", error: error instanceof Error ? error.message : "Could not verify training status." });
    }
    throw error;
  }
}

function mapBackendRunToFrontend(run: any, projectId: string, fallbackDatasetId = ""): TrainingRun {
  return {
    id: run.id,
    projectId,
    startedAt: toTs(run.startedAt),
    completedAt: toTs(run.completedAt),
    problemType: (run.problemType || "classification") as ProblemType,
    targetColumn: run.targetColumn || "",
    featureColumns: run.featureColumns || [],
    testSize: run.testSize ?? 0.2,
    cvFolds: run.cvFolds ?? 5,
    status: run.status,
    error: run.error ?? null,
    durationMs: Number(run.durationMs ?? 0),
    cacheHit: Boolean(run.cacheHit),
    cacheKey: run.cacheKey ?? null,
    params: run.params || {},
    envSnapshot: run.envSnapshot || {},
    mlflowRunId: run.mlflowRunId ?? null,
    models: (run.models || []).map((m: any) => ({
      id: m.id,
      name: m.name,
      algorithm: m.algorithm || m.name,
      framework: m.framework || "sklearn",
      problemType: (m.problemType || m.problem_type || run.problemType || "classification") as ProblemType,
      status: m.status === "failed" ? "failed" : "trained",
      metrics: m.metrics || {},
      cvScore: m.cvScore ?? m.cv_score ?? 0,
      cvStd: m.cvStd ?? m.cv_std ?? 0,
      trainScore: m.trainScore ?? m.train_score ?? 0,
      testScore: m.testScore ?? m.test_score ?? 0,
      fitTimeMs: m.fitTimeMs ?? m.fit_time_ms ?? 0,
      reportedScores: {
        trainScore: finiteScore(m.trainScore ?? m.train_score),
        testScore: finiteScore(m.testScore ?? m.test_score),
        cvScore: finiteScore(m.cvScore ?? m.cv_score),
        cvStd: finiteScore(m.cvStd ?? m.cv_std),
        fitTimeMs: finiteScore(m.fitTimeMs ?? m.fit_time_ms),
      },
      error: m.error ?? m.error_message ?? null,
      params: m.params || m.params_json || {},
      isBest: Boolean(m.isBest ?? m.is_best),
      isOverfit: Boolean(m.isOverfit ?? m.is_overfit),
      isUnderfit: false,
      trainingHistory: m.trainingHistory || m.training_history || undefined,
      optunaParams: m.optunaParams || m.optuna_params || undefined,
      decisionThreshold: m.decisionThreshold ?? m.decision_threshold ?? null,
      labelMap: m.labelMap || m.label_map || m.label_map_json || null,
      mlflowRunId: m.mlflowRunId || m.mlflow_run_id || undefined,
      modelKey: m.id,
    })),
    bestModelId: run.bestModelId || (run.models || []).find((m: any) => m.isBest || m.is_best)?.id,
    leaderboard: run.leaderboard || [],
    datasetVersionId: run.datasetId || fallbackDatasetId,
  };
}


function hydrateBackendProject(detail: api.BackendProjectDetail, existing?: Project): Project {
  const bp = detail.project;
  const datasets = detail.datasets || [];
  const rawDs = datasets.find(d => d.stage === "raw") || datasets[0];
  const latestDs = datasets[datasets.length - 1];
  const cleanDatasets = datasets.filter(d => d.stage === "clean");
  const latestClean = cleanDatasets[cleanDatasets.length - 1];
  const latestFeatureDs = [...datasets].reverse().find(d => d.stage === "features" || (d.cleaning_log as any)?.feature_steps?.length);
  const latestProfileDs = [...datasets].reverse().find(d => d.profile);

  const source: DataSource | undefined = rawDs
    ? {
        id: rawDs.id,
        projectId: bp.id,
        name: rawDs.original_filename || rawDs.name,
        format: mapSourceFormat(rawDs.format),
        modality: (rawDs.modality as "tabular" | "vision") || "tabular",
        metadata: rawDs.metadata || undefined,
        fileSizeBytes: rawDs.file_size_bytes || 0,
        rowCount: (latestDs || rawDs).row_count || 0,
        colCount: (latestDs || rawDs).col_count || 0,
        uploadedAt: toTs(rawDs.created_at),
      }
    : existing?.source;

  const allDatasets: DataSource[] = datasets.map(d => ({
    id: d.id,
    projectId: bp.id,
    name: d.name || d.original_filename,
    format: mapSourceFormat(d.format),
    modality: (d.modality as "tabular" | "vision") || "tabular",
    metadata: d.metadata || undefined,
    fileSizeBytes: d.file_size_bytes || 0,
    rowCount: d.row_count || 0,
    colCount: d.col_count || 0,
    uploadedAt: toTs(d.created_at),
  }));

  const profile: DatasetProfile | undefined = latestProfileDs?.profile || existing?.profile;

  const cleaning: CleaningResult | undefined = latestClean
    ? {
        steps: (latestClean.cleaning_log?.steps || []).map((s: any, idx: number) => ({
          id: s.id || `clean_${latestClean.id}_${idx}`,
          type: s.type,
          column: s.column,
          params: s.params || {},
          description: s.reason || s.description || String(s.type || "").replace(/_/g, " "),
          reason: s.reason || "",
          appliedAt: toTs(latestClean.created_at),
          autoGenerated: Boolean(s.autoGenerated),
        })),
        beforeRowCount: rawDs?.row_count ?? latestClean.row_count,
        afterRowCount: latestClean.row_count,
        beforeColCount: rawDs?.col_count ?? latestClean.col_count,
        afterColCount: latestClean.col_count,
        beforeQuality: rawDs?.profile?.qualityScore ?? profile?.qualityScore ?? 0,
        afterQuality: latestClean.profile?.qualityScore ?? profile?.qualityScore ?? 0,
        log: latestClean.cleaning_log?.log || [],
      }
    : existing?.cleaning;

  const hydratedRuns: TrainingRun[] = (detail.training_runs || []).map(r =>
    mapBackendRunToFrontend(r, bp.id, latestDs?.id || "")
  );
  const trainingRun: TrainingRun | undefined = hydratedRuns[0] || existing?.trainingRun;

  const predictionLogs: PredictionLog[] = (detail.prediction_logs || []).map((pl: any) => ({
    id: pl.id,
    deploymentId: pl.deploymentId,
    timestamp: toTs(pl.createdAt),
    input: pl.input || {},
    output: pl.output?.prediction ?? pl.output,
    latencyMs: Number(pl.latencyMs) || 0,
    status: "success",
    probability: typeof pl.output?.probability === "number" ? pl.output.probability : undefined,
    probabilities: pl.output?.probabilities || undefined,
  }));

  const latenciesByDep: Record<string, number[]> = {};
  for (const pl of predictionLogs) {
    if (!latenciesByDep[pl.deploymentId]) latenciesByDep[pl.deploymentId] = [];
    latenciesByDep[pl.deploymentId].push(pl.latencyMs);
  }

  const deployments: Deployment[] = (detail.deployments || []).map(d => {
    const depStatus: Deployment["status"] =
      d.status === "active"
        ? "active"
        : d.status === "rolled_back"
          ? "rolled_back"
          : d.status === "retired"
            ? "retired"
            : "deprecated";
    const problemType = d.problem_type || trainingRun?.problemType || "classification";
    const pct = computeLatencyPercentiles(latenciesByDep[d.id] || []);
    const matchedModel = hydratedRuns
      .flatMap(r => r.models)
      .find(m => m.id === d.model_artifact_id);
    return {
      id: d.id,
      projectId: bp.id,
      modelId: d.model_artifact_id,
      modelName: matchedModel?.name || "Model",
      version: d.version,
      stage: (d.stage as Deployment["stage"]) || "production",
      modelVersionId: d.model_version_id || null,
      endpoint: d.endpoint_path,
      status: depStatus,
      apiKey: d.api_key,
      curlExample: d.curl_example,
      decisionThreshold: matchedModel?.decisionThreshold ?? null,
      labelMap: matchedModel?.labelMap ?? null,
      featureViewId: d.feature_view_id ?? null,
      entityKeyColumn: d.entity_key_column ?? null,
      createdAt: toTs(d.created_at),
      schema: {
        input: (d.feature_columns || []).map(col => ({ name: col, type: "number", required: true })),
        output: [
          { name: "prediction", type: problemType === "classification" ? "string" : "number" },
          ...(problemType === "classification" ? [{ name: "confidence", type: "number" }] : []),
        ],
      },
      predictionCount: d.total_predictions || 0,
      latencyMsP50: pct.p50 || d.avg_latency_ms || 0,
      latencyMsP95: pct.p95 || d.avg_latency_ms || 0,
      latencyMsP99: pct.p99 || d.avg_latency_ms || 0,
    };
  });

  const driftReports: DriftReport[] = (detail.drift_reports || []).map((r: any) =>
    mapBackendDriftReport(r, profile?.rowCount || 0)
  );

  const currentStage: StageId = STAGE_ORDER.includes(bp.current_stage as StageId)
    ? (bp.current_stage as StageId)
    : (existing?.currentStage || "source");

  const hydratedFeatureSteps: FeatureStep[] = ((latestFeatureDs?.cleaning_log as any)?.feature_steps || []).map(
    (s: any, idx: number) => ({
      id: s.id || `feat_${latestFeatureDs?.id}_${idx}`,
      op: s.op,
      sourceColumns: s.sourceColumns || [],
      outputColumn: s.outputColumn || "",
      params: s.params || {},
      description: s.description || s.op,
      reason: s.reason || "",
      appliedAt: toTs(latestFeatureDs?.created_at),
      autoGenerated: Boolean(s.autoGenerated),
    })
  );

  const hydratedExplainability: Record<string, ExplainabilityResult> = {
    ...(existing?.explainability || {}),
  };
  for (const run of detail.training_runs ?? []) {
    for (const model of run.models ?? []) {
      if (model.explainability && model.id) hydratedExplainability[model.id] = model.explainability;
    }
  }

  const completed = new Set<StageId>();
  if (source) completed.add("source");
  if (profile) completed.add("profile");
  if (cleaning) completed.add("refine");
  if ((hydratedFeatureSteps.length || existing?.featureSteps?.length || 0) > 0) completed.add("compose");
  if (trainingRun) completed.add("train");
  if (Object.keys(hydratedExplainability).length > 0) completed.add("interpret");
  if (deployments.length > 0) completed.add("deploy");
  if (driftReports.length > 0) completed.add("monitor");

  const stages: Stage[] = STAGE_ORDER.map(id => ({
    id,
    name: STAGE_NAMES[id],
    description: stageDescription(id),
    status: completed.has(id) ? "completed" : id === currentStage ? "active" : "pending",
  }));

  return {
    id: bp.id,
    name: bp.name,
    description: bp.description || "",
    createdAt: toTs(bp.created_at),
    updatedAt: toTs(bp.updated_at),
    currentStage,
    stages,
    source,
    datasets: allDatasets.length > 0 ? allDatasets : existing?.datasets,
    activeDatasetId: latestDs?.id || existing?.activeDatasetId || source?.id,
    profile,
    cleaning,
    featureSteps: hydratedFeatureSteps.length > 0 ? hydratedFeatureSteps : (existing?.featureSteps || []),
    trainingRun,
    trainingRuns: hydratedRuns.length > 0 ? hydratedRuns : (existing?.trainingRuns || (trainingRun ? [trainingRun] : [])),
    explainability: hydratedExplainability,
    deployments: deployments.length > 0 ? deployments : (existing?.deployments || []),
    driftReports: driftReports.length > 0 ? driftReports : (existing?.driftReports || []),
    predictionLogs: predictionLogs.length > 0 ? predictionLogs : (existing?.predictionLogs || []),
    registeredModels: detail.registered_models || existing?.registeredModels || [],
    auditLogs: detail.audit_logs || existing?.auditLogs || [],
    feedbacks: detail.feedbacks || existing?.feedbacks || [],
    biDashboards: detail.bi_dashboards || existing?.biDashboards || [],
    insights: existing?.insights || [],
    logs: existing?.logs || [],
    tags: existing?.tags || [],
  };
}

async function ensureBackendProject(project: Project): Promise<void> {
  try {
    await api.getProjectDetail(project.id);
  } catch {
    try {
      await api.createProject(project.name, project.description, project.id);
    } catch {
      // Ignore 409 Conflict if created concurrently
    }
  }
}

// ============================================================
// STORE TYPE
// ============================================================

interface AutoSageStore {
  // bootstrap
  bootstrapped: boolean;
  // Backend connection status (replaces pyodide flags)
  backendReady: boolean;
  backendError: string | null;

  // Maps projectId → backend dataset ID for the current raw upload
  backendDatasetIds: Record<string, string>;
  // Maps projectId → backend deployment info {id, apiKey, curlExample}
  backendDeployments: Record<string, { id: string; apiKey: string; version: string; curlExample: string }[]>;

  // auth / org
  user: User | null;
  org: Organization | null;
  organizations: Organization[];
  planTier: string;

  // projects
  projects: Project[];
  currentProjectId: string | null;
  trainingJobs: Record<string, TrainingJobStatus>;

  // chat (per-project, in-memory)
  chatMessages: Record<string, ChatMessage[]>;

  // actions
  bootstrap: () => Promise<void>;
  checkBackend: () => Promise<void>;
  setUser: (user: User) => void;
  initOrg: (name: string) => Organization;
  hydrateAuth: () => Promise<void>;
  loginUser: (email: string, password: string) => Promise<void>;
  registerUser: (email: string, password: string, name?: string, orgName?: string) => Promise<void>;
  logoutUser: () => void;
  handleSessionExpired: () => void;
  switchOrganization: (orgId: string) => Promise<void>;
  rotatePersonalApiKey: () => Promise<string | null>;
  exportPythonScript: () => Promise<void>;
  exportModelOnnx: (artifactId: string) => Promise<void>;

  createProject: (name: string, description?: string) => Promise<string>;
  deleteProject: (id: string) => Promise<void>;
  selectProject: (id: string) => void;
  renameProject: (id: string, name: string) => Promise<void>;

  navigateStage: (stage: StageId) => void;
  completeStage: (stage: StageId) => Promise<void>;

  log: (level: SystemLog["level"], category: string, message: string, details?: any) => Promise<void>;
  clearLogs: () => Promise<void>;

  // source & multi-table BI
  uploadDataset: (file: File) => Promise<{ success: boolean; error?: string }>;
  uploadAdditionalDataset: (file: File) => Promise<{ success: boolean; datasetId?: string; error?: string }>;
  joinProjectDatasets: (payload: {
    leftDatasetId: string;
    rightDatasetId: string;
    leftKey: string;
    rightKey: string;
    joinType: "inner" | "left" | "right" | "outer";
    outputName?: string;
  }) => Promise<{ success: boolean; error?: string }>;
  saveBIDashboard: (name: string, layout: BIReportLayout, existingId?: string, description?: string | null) => Promise<BIDashboardConfig>;
  deleteBIDashboard: (dashboardId: string) => Promise<void>;

  // profile
  runProfile: (options?: { force?: boolean; stayOnStage?: boolean }) => Promise<void>;
  approveTypeConversions: (
    conversions: api.ApprovedTypeConversionInput[]
  ) => Promise<api.ApproveTypeConversionsResponse | null>;

  // refine
  applyCleaning: (steps: CleaningStep[]) => Promise<CleaningResult | null>;
  autoClean: () => Promise<void>;

  // compose
  applyFeatureSteps: (steps: FeatureStep[]) => Promise<void>;

  // vision ingest
  uploadVisionDataset: (file: File) => Promise<{ success: boolean; profile?: any; error?: string }>;
  loadSampleVisionDataset: (taskType?: "classification" | "object_detection") => Promise<{ success: boolean; profile?: any; error?: string }>;

  // train
  runAutoML: (
    targetColumn: string,
    problemType: ProblemType,
    testSize: number,
    cvFolds: number,
    options?: {
      includeNeuralNetwork?: boolean;
      dlEpochs?: number;
      force?: boolean;
      enableOptuna?: boolean;
      optunaTrials?: number;
      customConfig?: CustomTrainingConfig;
    }
  ) => Promise<void>;
  runVisionTraining: (options?: {
    epochs?: number;
    imageSize?: number;
    learningRate?: number;
    testSize?: number;
    architecture?: "compact_cnn" | "resnet18" | "mobilenet_v3_small" | "yolo_detector";
    pretrained?: boolean;
    taskType?: "classification" | "object_detection";
  }) => Promise<void>;
  selectActiveTrainingRun: (runId: string) => void;

  // interpret
  runExplainability: (modelId: string, modelKey: string, problemType: string) => Promise<void>;

  // deploy
  deployModel: (modelId: string, stage?: "staging" | "production") => Promise<Deployment | null>;
  rollbackDeployment: (deploymentId: string) => Promise<void>;
  predict: (
    deploymentId: string,
    input: Record<string, any>,
    options?: { entityId?: string; featureViewId?: string }
  ) => Promise<PredictionLog | null>;
  predictVision: (deploymentId: string, file: File) => Promise<PredictionLog | null>;
  submitFeedback: (deploymentId: string, predictionLogId: string | null, actualValue: any) => Promise<void>;

  // governance registry
  refreshProjectDetail: (projectId?: string) => Promise<void>;
  registerModelVersion: (modelArtifactId: string, registeredModelName?: string, initialStage?: "draft" | "staging", notes?: string) => Promise<void>;
  approveModelVersion: (versionId: string, approved: boolean, notes?: string) => Promise<void>;
  promoteModelVersion: (versionId: string, targetStage: "draft" | "staging" | "production" | "archived", force?: boolean, reason?: string) => Promise<void>;
  rollbackModelVersion: (versionId: string, reason?: string) => Promise<void>;

  // monitor
  runDriftCheck: (deploymentId: string, driftLevel?: "none" | "low" | "medium" | "high") => Promise<void>;

  // evolve
  triggerRetrain: () => Promise<void>;

  // chat
  askAssistant: (question: string) => Promise<string>;

  // insights
  refreshInsights: () => Promise<void>;
  applyInsight: (insightId: string) => Promise<void>;
  dismissInsight: (insightId: string) => Promise<void>;

  // chart
  computeChart: (chartType: string, params: Record<string, any>) => Promise<any>;

  // pyodide bridge access
  generatePythonCode: (prompt: string) => Promise<string>;
}

// ============================================================
// STORE IMPLEMENTATION
// ============================================================

export function buildSafeStudioHistory(messages: ChatMessage[]) {
  return (messages || []).slice(-10).map(m => ({
    role: m.role === "assistant" ? "assistant" : "user",
    content: String(m.content || ""),
  }));
}

export function buildSafeStudioContext(project: Project) {
  const safeDeployments = (project.deployments || []).map(d => ({
    id: d.id,
    modelName: d.modelName,
    version: d.version,
    stage: d.stage,
    status: d.status,
    endpoint: d.endpoint,
    predictionCount: d.predictionCount,
    createdAt: d.createdAt,
  }));

  return {
    projectName: project.name,
    currentStage: project.currentStage,
    dataset: project.source
      ? {
          id: project.source.id,
          name: project.source.name,
          format: project.source.format,
          rowCount: project.source.rowCount,
          colCount: project.source.colCount,
        }
      : undefined,
    profile: project.profile
      ? {
          qualityScore: project.profile.qualityScore,
          detectedTargetColumn: project.profile.detectedTargetColumn,
          detectedProblemType: project.profile.detectedProblemType,
          columns: (project.profile.columns || []).slice(0, 30).map(c => ({
            name: c.name,
            type: c.type,
            nullPct: c.nullPct,
          })),
        }
      : undefined,
    trainingRun: project.trainingRun
      ? {
          problemType: project.trainingRun.problemType,
          targetColumn: project.trainingRun.targetColumn,
          models: (project.trainingRun.models || []).map(m => ({
            name: m.name,
            algorithm: m.algorithm,
            isBest: m.isBest,
            cvScore: m.cvScore,
            testScore: m.testScore,
          })),
        }
      : undefined,
    deployments: safeDeployments,
    driftReports: (project.driftReports || []).slice(0, 5).map(r => ({
      overallDriftScore: r.overallDriftScore,
      driftDetected: r.driftDetected,
      retrainingRecommended: r.retrainingRecommended,
    })),
  };
}

let activeAuthGeneration = 0;

function readUnverifiedJwtScope(token: string | null): { userId?: string; orgId?: string } {
  if (!token) return {};
  try {
    const parts = token.split(".");
    if (parts.length < 2) return {};
    const b64 = parts[1].replace(/-/g, "+").replace(/_/g, "/");
    const padded = b64 + "=".repeat((4 - (b64.length % 4)) % 4);
    const jsonStr = typeof atob === "function" ? atob(padded) : Buffer.from(padded, "base64").toString("utf-8");
    const payload = JSON.parse(jsonStr);
    return {
      userId: typeof payload?.sub === "string" ? payload.sub : undefined,
      orgId: typeof payload?.org_id === "string" ? payload.org_id : undefined,
    };
  } catch {
    return {};
  }
}

export const useAutoSage = create<AutoSageStore>((set, get) => ({
  bootstrapped: false,
  backendReady: false,
  backendError: null,
  backendDatasetIds: {},
  backendDeployments: {},

  user: null,
  org: null,
  organizations: [],
  planTier: "free",

  projects: [],
  currentProjectId: null,
  trainingJobs: {},
  chatMessages: {},

  // ----------------------------------------------------------
  // BOOTSTRAP (RACE-SAFE & NAMESPACE-ISOLATED)
  // ----------------------------------------------------------
  bootstrap: async () => {
    if (get().bootstrapped) return;
    const gen = activeAuthGeneration;
    const rawToken = api.getAuthToken();

    // Never expose anonymous cache before an active session token's namespace is resolved
    if (rawToken) {
      const claimScope = readUnverifiedJwtScope(rawToken);
      db.setCacheNamespace(db.normalizeCacheNamespace(claimScope.userId, claimScope.orgId));
    } else {
      db.setCacheNamespace("anon");
    }

    await get().checkBackend();
    if (gen !== activeAuthGeneration) return;

    if (get().backendReady) {
      await get().hydrateAuth();
      if (gen !== activeAuthGeneration) return;
    }

    const activeUser = get().user;
    const activeOrg = get().org;
    const finalNs = db.normalizeCacheNamespace(activeUser?.id, activeOrg?.id || activeUser?.orgId);
    db.setCacheNamespace(finalNs);
    await db.clearUnscopedLegacyProjects().catch(() => {});
    if (gen !== activeAuthGeneration) return;

    const [cached, savedLogs] = await Promise.all([
      db.listProjects(finalNs),
      db.readLogs().catch(() => [] as SystemLog[]),
    ]);
    if (gen !== activeAuthGeneration) return;
    const recentSavedLogs = savedLogs.slice(-500);
    const hydratedCached = cached.map(p => (
      p.logs?.length ? p : { ...p, logs: recentSavedLogs }
    ));

    const initialDatasetIds: Record<string, string> = {};
    const initialDeployments: Record<string, { id: string; apiKey: string; version: string; curlExample: string }[]> = {};
    for (const p of hydratedCached) {
      const dsId = p.activeDatasetId || p.source?.id;
      if (dsId) initialDatasetIds[p.id] = dsId;
      const deps = (p.deployments || [])
        .filter(d => d.apiKey)
        .map(d => ({ id: d.id, apiKey: d.apiKey || "", version: d.version, curlExample: d.curlExample || "" }));
      if (deps.length > 0) initialDeployments[p.id] = deps;
    }

    set({
      projects: hydratedCached,
      currentProjectId: get().currentProjectId && hydratedCached.some(p => p.id === get().currentProjectId)
        ? get().currentProjectId
        : (hydratedCached[0]?.id || null),
      backendDatasetIds: initialDatasetIds,
      backendDeployments: initialDeployments,
      bootstrapped: true,
    });

    if (!get().backendReady) return;

    try {
      const backendList = await api.listProjects();
      if (gen !== activeAuthGeneration) return;

      const cachedMap = new Map(cached.map(p => [p.id, p]));
      const details = await Promise.all(
        backendList.map(bp => api.getProjectDetail(bp.id).catch(() => null))
      );
      if (gen !== activeAuthGeneration) return;

      const hydrated: Project[] = [];
      const syncedDatasetIds: Record<string, string> = {};
      const syncedDeployments: Record<string, { id: string; apiKey: string; version: string; curlExample: string }[]> = {};
      const seenBackendIds = new Set<string>();

      for (const detail of details) {
        if (!detail) continue;
        seenBackendIds.add(detail.project.id);
        const merged = hydrateBackendProject(detail, cachedMap.get(detail.project.id));
        merged.isLocalOnly = false;
        hydrated.push(merged);
        if (merged.activeDatasetId) syncedDatasetIds[merged.id] = merged.activeDatasetId;
        const deps = merged.deployments
          .filter(d => d.apiKey)
          .map(d => ({ id: d.id, apiKey: d.apiKey || "", version: d.version, curlExample: d.curlExample || "" }));
        if (deps.length > 0) syncedDeployments[merged.id] = deps;
      }

      // Only preserve offline localOnly drafts explicitly owned by this exact (user, org) namespace
      const localOnly = cached.filter(
        p => !seenBackendIds.has(p.id) && p.isLocalOnly === true && p.localOwnerNs === finalNs
      );
      for (const stale of cached) {
        if (!seenBackendIds.has(stale.id) && !(stale.isLocalOnly === true && stale.localOwnerNs === finalNs)) {
          await db.deleteProject(stale.id, finalNs);
        }
      }
      if (gen !== activeAuthGeneration) return;

      const allProjects = [...hydrated, ...localOnly].map(p => (
        p.logs?.length ? p : { ...p, logs: recentSavedLogs }
      ));
      for (const lo of localOnly) {
        if (lo.activeDatasetId || lo.source?.id) {
          syncedDatasetIds[lo.id] = (lo.activeDatasetId || lo.source?.id)!;
        }
      }
      await Promise.all(hydrated.map(p => db.saveProject(p, finalNs)));
      if (gen !== activeAuthGeneration) return;

      set(state => ({
        projects: allProjects,
        currentProjectId: state.currentProjectId && allProjects.some(p => p.id === state.currentProjectId)
          ? state.currentProjectId
          : (allProjects[0]?.id || null),
        backendDatasetIds: syncedDatasetIds,
        backendDeployments: syncedDeployments,
      }));
    } catch (e: any) {
      if (gen !== activeAuthGeneration) return;
      await get().log("warn", "system", `Project sync warning: ${e?.message || e}`);
    }
  },

  checkBackend: async () => {
    try {
      const healthy = await api.checkBackendHealth();
      set({ backendReady: healthy, backendError: healthy ? null : "Backend offline" });
      if (healthy) {
        await get().log("info", "system", "AutoSage Core Engine connected — FastAPI backend online");
      } else {
        const apiTarget = api.getApiBase() || (typeof window !== "undefined" ? window.location.origin : "http://localhost:8000");
        await get().log("warn", "system", "Backend not reachable at " + apiTarget + ". Start the core-engine server.");
      }
    } catch (e: any) {
      set({ backendReady: false, backendError: e?.message || "Backend connection failed" });
    }
  },

  setUser: (user) => set({ user }),
  initOrg: (name) => {
    const org: Organization = {
      id: uid("org"),
      name,
      createdAt: now(),
    };
    set({ org });
    return org;
  },
  hydrateAuth: async () => {
    const gen = activeAuthGeneration;
    if (!api.getAuthToken()) {
      db.setCacheNamespace("anon");
      set({ user: null, org: null, organizations: [], planTier: "free" });
      return;
    }
    try {
      const me = await api.authMe();
      if (gen !== activeAuthGeneration) return;
      db.setCacheNamespace(db.normalizeCacheNamespace(me.user_id, me.org_id));
      set({
        user: {
          id: me.user_id,
          email: me.email,
          name: me.name || me.email,
          role: me.role,
          orgId: me.org_id || "",
          apiKey: me.api_key,
          createdAt: now(),
        },
        org: me.org_id ? { id: me.org_id, name: me.org_name || "Workspace", planTier: me.plan_tier, createdAt: now() } : null,
        organizations: (me.organizations || []).map((o: any) => ({
          id: o.id,
          name: o.name,
          planTier: o.plan_tier,
          role: o.role,
          active: o.active,
          createdAt: now(),
        })),
        planTier: me.plan_tier || "free",
      });
    } catch {
      if (gen !== activeAuthGeneration) return;
      api.setAuthToken(null);
      db.setCacheNamespace("anon");
      set({
        user: null,
        org: null,
        organizations: [],
        planTier: "free",
        projects: [],
        currentProjectId: null,
        trainingJobs: {},
        chatMessages: {},
        backendDatasetIds: {},
        backendDeployments: {},
      });
    }
  },
  loginUser: async (email, password) => {
    const genBefore = activeAuthGeneration;
    const res = await api.authLogin({ email, password });
    if (genBefore !== activeAuthGeneration) return;
    activeAuthGeneration++;
    const gen = activeAuthGeneration;
    api.setAuthToken(res.access_token);
    db.setCacheNamespace(db.normalizeCacheNamespace(res.user_id, res.org_id));
    await db.clearUnscopedLegacyProjects().catch(() => {});
    if (gen !== activeAuthGeneration) return;
    set({
      projects: [],
      currentProjectId: null,
      trainingJobs: {},
      chatMessages: {},
      backendDatasetIds: {},
      backendDeployments: {},
      bootstrapped: false,
    });
    await get().bootstrap();
  },
  registerUser: async (email, password, name, orgName) => {
    const genBefore = activeAuthGeneration;
    const res = await api.authRegister({ email, password, name, org_name: orgName });
    if (genBefore !== activeAuthGeneration) return;
    activeAuthGeneration++;
    const gen = activeAuthGeneration;
    api.setAuthToken(res.access_token);
    db.setCacheNamespace(db.normalizeCacheNamespace(res.user_id, res.org_id));
    await db.clearUnscopedLegacyProjects().catch(() => {});
    if (gen !== activeAuthGeneration) return;
    set({
      projects: [],
      currentProjectId: null,
      trainingJobs: {},
      chatMessages: {},
      backendDatasetIds: {},
      backendDeployments: {},
      bootstrapped: false,
    });
    await get().bootstrap();
  },
  logoutUser: () => {
    void api.authLogout().catch(() => {});
    get().handleSessionExpired();
  },
  handleSessionExpired: () => {
    activeAuthGeneration++;
    const prevNs = db.getCacheNamespace();
    api.setAuthToken(null);
    db.setCacheNamespace("anon");
    void db.clearNamespaceCache(prevNs);
    void db.clearUnscopedLegacyProjects();
    set({
      user: null,
      org: null,
      organizations: [],
      planTier: "free",
      projects: [],
      currentProjectId: null,
      trainingJobs: {},
      chatMessages: {},
      backendDatasetIds: {},
      backendDeployments: {},
      bootstrapped: false,
    });
  },
  switchOrganization: async (orgId) => {
    const genBefore = activeAuthGeneration;
    const res = await api.switchOrg(orgId);
    if (genBefore !== activeAuthGeneration) return;
    activeAuthGeneration++;
    const gen = activeAuthGeneration;
    api.setAuthToken(res.access_token);
    db.setCacheNamespace(db.normalizeCacheNamespace(res.user_id, res.org_id));
    if (gen !== activeAuthGeneration) return;
    set({
      projects: [],
      currentProjectId: null,
      trainingJobs: {},
      chatMessages: {},
      backendDatasetIds: {},
      backendDeployments: {},
      bootstrapped: false,
    });
    await get().bootstrap();
  },
  rotatePersonalApiKey: async () => {
    const res = await api.rotatePersonalApiKey();
    set(state => ({
      user: state.user ? { ...state.user, apiKey: res.api_key } : null,
    }));
    return res.api_key;
  },

  // ----------------------------------------------------------
  // PROJECTS
  // ----------------------------------------------------------
  createProject: async (name, description = "") => {
    let projectId = uid("proj");
    let createdAt = now();
    let updatedAt = createdAt;
    let isLocalOnly = false;

    try {
      const backendProj = await api.createProject(name, description);
      projectId = backendProj.id;
      createdAt = toTs(backendProj.created_at);
      updatedAt = toTs(backendProj.updated_at);
      if (!get().backendReady) {
        set({ backendReady: true, backendError: null });
      }
    } catch (e: any) {
      isLocalOnly = true;
      await get().log("warn", "project", `Backend createProject fallback (local ID ${projectId}): ${e?.message || e}`);
      toast.warning(`Project "${name}" saved locally only — backend sync failed: ${e?.message || e}`);
    }

    const project: Project = {
      id: projectId,
      name,
      description,
      createdAt,
      updatedAt,
      currentStage: "source",
      stages: createInitialStages(),
      source: undefined,
      activeDatasetId: undefined,
      profile: undefined,
      cleaning: undefined,
      featureSteps: [],
      trainingRun: undefined,
      explainability: {},
      deployments: [],
      driftReports: [],
      predictionLogs: [],
      insights: [],
      logs: [],
      tags: [],
      isLocalOnly,
      localOwnerNs: isLocalOnly ? db.getCacheNamespace() : undefined,
    };
    await db.saveProject(project);
    set(state => ({
      projects: [project, ...state.projects],
      currentProjectId: project.id,
      chatMessages: { ...state.chatMessages, [project.id]: [] },
    }));
    await get().log("info", "project", `Created project "${name}"`, { projectId: project.id });
    return project.id;
  },

  deleteProject: async (id) => {
    try {
      await api.deleteProject(id);
    } catch {
      // Ignore 404 or offline errors when removing local state
    }
    await db.deleteProject(id);
    set(state => {
      const projects = state.projects.filter(p => p.id !== id);
      const currentProjectId = state.currentProjectId === id ? (projects[0]?.id || null) : state.currentProjectId;
      const newChat = { ...state.chatMessages };
      delete newChat[id];
      const newDatasetIds = { ...state.backendDatasetIds };
      delete newDatasetIds[id];
      const newDeps = { ...state.backendDeployments };
      delete newDeps[id];
      return {
        projects,
        currentProjectId,
        chatMessages: newChat,
        backendDatasetIds: newDatasetIds,
        backendDeployments: newDeps,
      };
    });
  },

  selectProject: (id) => set({ currentProjectId: id }),

  renameProject: async (id, name) => {
    const project = get().projects.find(p => p.id === id);
    if (!project) return;
    try {
      await api.updateProject(id, { name });
    } catch {
      // Best-effort backend sync
    }
    const updated = { ...project, name, updatedAt: now() };
    await db.saveProject(updated);
    set(state => ({
      projects: state.projects.map(p => p.id === id ? updated : p),
    }));
  },

  // ----------------------------------------------------------
  // STAGE NAVIGATION
  // ----------------------------------------------------------
  navigateStage: (arg1: any, arg2?: any) => {
    let pid = get().currentProjectId;
    let stage: StageId = arg1;
    if (arg2) {
      pid = arg1;
      stage = arg2;
    }
    if (!pid || !stage) return;

    set(state => ({
      projects: state.projects.map(p =>
        p.id === pid
          ? {
              ...p,
              currentStage: stage,
              stages: p.stages.map(s =>
                s.id === stage ? { ...s, status: s.status === "pending" ? "active" : s.status } : s
              ),
              updatedAt: now(),
            }
          : p
      ),
    }));
    // persist
    const project = get().projects.find(p => p.id === pid);
    if (project) db.saveProject(project);
    api.updateProject(pid, { current_stage: stage }).catch(() => {});
  },

  completeStage: async (stage) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const targetStage = nextStage(stage);
    set(state => ({
      projects: state.projects.map(p =>
        p.id === pid
          ? {
              ...p,
              stages: p.stages.map(s =>
                s.id === stage ? { ...s, status: "completed", completedAt: now() } : s
              ),
              currentStage: targetStage,
              updatedAt: now(),
            }
          : p
      ),
    }));
    const project = get().projects.find(p => p.id === pid);
    if (project) await db.saveProject(project);
    api.updateProject(pid, { current_stage: targetStage }).catch(() => {});
    await get().refreshInsights();
    await get().log("audit", "stage", `Completed stage: ${stage}`);
  },

  // ----------------------------------------------------------
  // LOGGING
  // ----------------------------------------------------------
  log: async (level, category, message, details) => {
    const entry: SystemLog = {
      id: uid("log"),
      timestamp: now(),
      level,
      category,
      message,
      details,
    };
    await db.appendLog(entry);
    // Keep in-memory project log slice up to 500 entries without rewriting whole project in IndexedDB
    const pid = get().currentProjectId;
    if (pid) {
      set(state => ({
        projects: state.projects.map(p =>
          p.id === pid
            ? { ...p, logs: [...p.logs, entry].slice(-500) }
            : p
        ),
      }));
    }
  },

  clearLogs: async () => {
    await db.clearLogs();
    set(state => ({
      projects: state.projects.map(p => ({ ...p, logs: [] })),
    }));
  },

  // ----------------------------------------------------------
  // SOURCE: UPLOAD
  // ----------------------------------------------------------
  uploadDataset: async (file) => {
    const pid = get().currentProjectId;
    if (!pid) return { success: false, error: "No active project" };
    const currentProject = get().projects.find(p => p.id === pid);
    if (!currentProject) return { success: false, error: "Project not found" };

    await get().log("info", "source", `Uploading ${file.name} (${formatBytes(file.size)}) to backend...`);

    try {
      await ensureBackendProject(currentProject);
      // Upload to FastAPI backend — DuckDB handles CSV/Excel/Parquet/JSON
      const result = await api.uploadDataset(file, pid);

      const source: DataSource = {
        id: result.id,
        projectId: pid,
        name: file.name,
        format: mapSourceFormat(file.name.split(".").pop()),
        fileSizeBytes: file.size,
        rowCount: result.row_count,
        colCount: result.col_count,
        uploadedAt: now(),
      };

      set(state => {
        const nextDeps = { ...state.backendDeployments };
        delete nextDeps[pid];
        return {
          backendDatasetIds: { ...state.backendDatasetIds, [pid]: result.id },
          backendDeployments: nextDeps,
          projects: state.projects.map(p =>
            p.id === pid
              ? {
                  ...p,
                  source,
                  datasets: [...(p.datasets || []), source],
                  activeDatasetId: result.id,
                  profile: undefined,
                  cleaning: undefined,
                  featureSteps: [],
                  trainingRun: undefined,
                  trainingRuns: [],
                  explainability: {},
                  deployments: [],
                  driftReports: [],
                  predictionLogs: [],
                  registeredModels: [],
                  auditLogs: [],
                  feedbacks: [],
                  biDashboards: [],
                  insights: [],
                  stages: createInitialStages().map(s => ({
                    ...s,
                    status: s.id === "source" ? "completed" : s.id === "profile" ? "active" : "pending",
                  })),
                  currentStage: "profile",
                  updatedAt: now(),
                }
              : p
          ),
        };
      });

      const project = get().projects.find(p => p.id === pid);
      if (project) await db.saveProject(project);

      await get().log("audit", "source", `Uploaded ${result.row_count.toLocaleString()} rows × ${result.col_count} columns from ${file.name}`);
      return { success: true };
    } catch (e: any) {
      const msg = e?.message || String(e);
      await get().log("error", "source", `Upload failed: ${msg}`);
      return { success: false, error: msg };
    }
  },

  uploadAdditionalDataset: async (file) => {
    const pid = get().currentProjectId;
    if (!pid) return { success: false, error: "No active project" };
    const currentProject = get().projects.find(p => p.id === pid);
    if (!currentProject) return { success: false, error: "Project not found" };

    try {
      await ensureBackendProject(currentProject);
      const result = await api.uploadDataset(file, pid);
      const extra: DataSource = {
        id: result.id,
        projectId: pid,
        name: file.name,
        format: mapSourceFormat(file.name.split(".").pop()),
        modality: "tabular",
        fileSizeBytes: file.size,
        rowCount: result.row_count,
        colCount: result.col_count,
        uploadedAt: now(),
      };
      set(state => ({
        projects: state.projects.map(p =>
          p.id === pid
            ? { ...p, datasets: [...(p.datasets || []), extra], updatedAt: now() }
            : p
        ),
      }));
      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      await get().log("audit", "source", `Added secondary dataset table ${file.name} (${result.row_count}×${result.col_count}) for joining`);
      return { success: true, datasetId: result.id };
    } catch (e: any) {
      return { success: false, error: e?.message || String(e) };
    }
  },

  joinProjectDatasets: async (payload) => {
    const pid = get().currentProjectId;
    if (!pid) return { success: false, error: "No active project" };
    try {
      const res = await api.joinDatasets(pid, {
        left_dataset_id: payload.leftDatasetId,
        right_dataset_id: payload.rightDatasetId,
        left_key: payload.leftKey,
        right_key: payload.rightKey,
        join_type: payload.joinType,
        output_name: payload.outputName,
      });
      await get().refreshProjectDetail();
      if (res?.dataset?.id) {
        set(state => ({
          backendDatasetIds: { ...state.backendDatasetIds, [pid]: res.dataset.id },
          projects: state.projects.map(p =>
            p.id === pid
              ? {
                  ...p,
                  activeDatasetId: res.dataset.id,
                  profile: res.profile || p.profile,
                  source: {
                    id: res.dataset.id,
                    projectId: pid,
                    name: res.dataset.name,
                    format: "parquet",
                    modality: "tabular",
                    fileSizeBytes: 0,
                    rowCount: res.dataset.row_count,
                    colCount: res.dataset.col_count,
                    uploadedAt: now(),
                  },
                  currentStage: "profile",
                }
              : p
          ),
        }));
      }
      await get().log("audit", "source", `Joined datasets (${payload.joinType} join on ${payload.leftKey}=${payload.rightKey}) -> ${res?.dataset?.row_count ?? "?"} rows`);
      return { success: true };
    } catch (e: any) {
      return { success: false, error: e?.message || String(e) };
    }
  },

  saveBIDashboard: async (name, layout, existingId, description) => {
    const pid = get().currentProjectId;
    if (!pid) throw new Error("Select a project before saving a report.");
    const dashboard = await api.saveBIDashboard(pid, { id: existingId, name, layout, description });
    await get().refreshProjectDetail();
    await get().log("audit", "discover", `Saved BI dashboard '${name}' (${layout.widgets.length} widgets)`);
    return dashboard;
  },

  deleteBIDashboard: async (dashboardId) => {
    await api.deleteBIDashboard(dashboardId);
    await get().refreshProjectDetail();
    await get().log("audit", "discover", `Deleted BI dashboard ${dashboardId}`);
  },

  // ----------------------------------------------------------
  // PROFILE
  // ----------------------------------------------------------
  runProfile: async (options) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const project = get().projects.find(p => p.id === pid);
    if (!project || !project.source) return;

    const datasetId = resolveDatasetId(project, get().backendDatasetIds);
    if (!datasetId) {
      await get().log("error", "profile", "No dataset ID available — re-upload dataset.");
      return;
    }

    await get().log("info", "profile", options?.force ? "Re-profiling dataset (cache bypassed)..." : "Running dataset profiling via DuckDB backend...");
    try {
      // Sub-second profiling via DuckDB SQL on the backend
      const profile = await api.profileDataset(datasetId, Boolean(options?.force));
      set(state => ({
        projects: state.projects.map(p =>
          p.id === pid
            ? {
                ...p,
                profile,
                stages: p.stages.map(s => s.id === "profile" ? { ...s, status: "completed", completedAt: now() } : s),
                currentStage: options?.stayOnStage === false ? "refine" : p.currentStage,
                updatedAt: now(),
              }
            : p
        ),
      }));
      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      await get().log("audit", "profile", `Profiled: quality=${profile.qualityScore}/100, target="${profile.detectedTargetColumn}"`);
      await get().refreshInsights();
    } catch (e: any) {
      await get().log("error", "profile", `Profiling failed: ${e?.message || e}`);
      throw e;
    }
  },

  approveTypeConversions: async (conversions) => {
    const pid = get().currentProjectId;
    if (!pid || conversions.length === 0) return null;
    const project = get().projects.find(p => p.id === pid);
    const datasetId = resolveDatasetId(project, get().backendDatasetIds);
    if (!datasetId) {
      throw new Error("Backend dataset ID not found — re-upload the dataset.");
    }

    try {
      const result = await api.approveDatasetTypes(datasetId, conversions);
      set(state => ({
        backendDatasetIds: { ...state.backendDatasetIds, [pid]: result.dataset_id },
        projects: state.projects.map(p =>
          p.id === pid
            ? {
                ...p,
                activeDatasetId: result.dataset_id,
                profile: result.profile,
                updatedAt: now(),
              }
            : p
        ),
      }));
      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      await get().log("audit", "profile", `Approved type conversions: ${result.converted_columns.join(", ")}`);
      await get().refreshInsights();
      return result;
    } catch (e: any) {
      await get().log("error", "profile", `Type conversion failed: ${e?.message || e}`);
      throw e;
    }
  },

  // ----------------------------------------------------------
  // REFINE: CLEANING
  // ----------------------------------------------------------
  applyCleaning: async (steps) => {
    const pid = get().currentProjectId;
    if (!pid) return null;

    const project = get().projects.find(p => p.id === pid);
    const datasetId = resolveDatasetId(project, get().backendDatasetIds);
    if (!datasetId) {
      await get().log("error", "refine", "Backend dataset ID not found — re-upload the dataset.");
      return null;
    }

    try {
      // Map CleaningStep[] → backend format
      const backendSteps = steps.map(s => ({
        type: s.type,
        column: s.column,
        params: s.params || {},
      }));

      const result = await api.cleanDataset(datasetId, backendSteps);

      // Track the cleaned dataset ID as the new active dataset
      set(state => ({
        backendDatasetIds: { ...state.backendDatasetIds, [pid]: result.clean_dataset_id },
      }));

      const mergedSteps: CleaningStep[] = steps.map((s, i) => ({
        ...s,
        id: s.id || uid("step"),
        appliedAt: now(),
        description: s.description || s.type.replace(/_/g, " "),
        reason: s.reason || "",
      }));

      const cleaning: CleaningResult = {
        steps: mergedSteps,
        beforeRowCount: result.before_row_count,
        afterRowCount: result.after_row_count,
        beforeColCount: result.before_col_count,
        afterColCount: result.after_col_count,
        beforeQuality: result.before_quality,
        afterQuality: result.after_quality,
        log: result.log,
      };

      set(state => ({
        projects: state.projects.map(p =>
          p.id === pid
            ? {
                ...p,
                activeDatasetId: result.clean_dataset_id,
                profile: result.profile || p.profile,
                source: p.source
                  ? { ...p.source, rowCount: result.after_row_count, colCount: result.after_col_count }
                  : p.source,
                cleaning,
                stages: p.stages.map(s => s.id === "refine" ? { ...s, status: "completed", completedAt: now() } : s),
                currentStage: p.currentStage,
                updatedAt: now(),
              }
            : p
        ),
      }));

      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      await get().log("audit", "refine", `Applied ${steps.length} cleaning step(s). Quality: ${result.before_quality.toFixed(0)}→${result.after_quality.toFixed(0)}`);
      await get().refreshInsights();
      return cleaning;
    } catch (e: any) {
      await get().log("error", "refine", `Cleaning failed: ${e?.message || e}`);
      throw e;
    }
  },

  autoClean: async () => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const project = get().projects.find(p => p.id === pid);
    if (!project || !project.profile) return;

    if (!get().backendReady) {
      const msg = "Backend is offline — cleaning rules can only run when the backend is online.";
      await get().log("error", "refine", msg);
      throw new Error(msg);
    }

    const datasetId = resolveDatasetId(project, get().backendDatasetIds);
    if (!datasetId) {
      const msg = "Backend dataset ID not found — upload or sync dataset before running backend cleaning rules.";
      await get().log("error", "refine", msg);
      throw new Error(msg);
    }

    // Backend is the single source of cleaning rules; column removals are never preselected/auto-applied.
    const { steps: backendSteps } = await api.getAutoCleanSteps(datasetId);
    const nonDestructiveSteps = (backendSteps || []).filter(
      (s: any) => s.type !== "drop_column" && s.preselected !== false
    );
    if (nonDestructiveSteps.length === 0) {
      const msg = "No preselected cleaning steps returned by backend. Review suggested column removals manually in Refine stage.";
      await get().log("info", "refine", msg);
      throw new Error(msg);
    }

    const cleaningSteps: CleaningStep[] = nonDestructiveSteps.map((s: any) => ({
      id: uid("step"),
      type: s.type as CleaningStep["type"],
      column: s.column,
      params: s.params || {},
      description: s.reason || s.type.replace(/_/g, " "),
      reason: s.reason || "",
      appliedAt: 0,
      autoGenerated: true,
    }));
    await get().applyCleaning(cleaningSteps);
  },

  // ----------------------------------------------------------
  // COMPOSE: FEATURE ENGINEERING
  // ----------------------------------------------------------
  applyFeatureSteps: async (steps) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const project = get().projects.find(p => p.id === pid);
    const datasetId = resolveDatasetId(project, get().backendDatasetIds);
    if (!datasetId) {
      await get().log("error", "compose", "Backend dataset ID not found — re-upload dataset.");
      throw new Error("Dataset ID not found");
    }

    try {
      const result = await api.applyFeatureSteps(
        datasetId,
        steps.map(s => ({
          op: s.op,
          sourceColumns: s.sourceColumns,
          outputColumn: s.outputColumn,
          params: s.params || {},
        }))
      );

      const mergedSteps: FeatureStep[] = steps.map((s) => ({
        ...s,
        id: uid("feat"),
        appliedAt: now(),
        description: s.description || s.op,
        reason: s.reason || "",
      }));

      set(state => ({
        backendDatasetIds: { ...state.backendDatasetIds, [pid]: result.dataset_id },
        projects: state.projects.map(p =>
          p.id === pid
            ? {
                ...p,
                activeDatasetId: result.dataset_id,
                profile: result.profile || p.profile,
                source: p.source
                  ? { ...p.source, rowCount: result.after_row_count, colCount: result.after_col_count }
                  : p.source,
                featureSteps: [...(p.featureSteps || []), ...mergedSteps],
                stages: p.stages.map(s => s.id === "compose" ? { ...s, status: "completed", completedAt: now() } : s),
                currentStage: p.currentStage === "compose" ? "compose" : p.currentStage,
                updatedAt: now(),
              }
            : p
        ),
      }));
      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      await get().log(
        "audit",
        "compose",
        `Applied ${steps.length} feature step(s) on backend (${result.before_col_count}→${result.after_col_count} columns)`
      );
      await get().refreshInsights();
    } catch (e: any) {
      await get().log("error", "compose", `Feature engineering error: ${e?.message || e}`);
      throw e;
    }
  },

  // ----------------------------------------------------------
  // TRAIN: AUTOML
  // ----------------------------------------------------------
  runAutoML: async (targetColumn, problemType, testSize, cvFolds, options) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const generation = activeAuthGeneration;

    const project = get().projects.find(p => p.id === pid);
    const datasetId = resolveDatasetId(project, get().backendDatasetIds);
    if (!datasetId) {
      const msg = "No uploaded dataset found for training — upload a dataset first.";
      await get().log("error", "train", msg);
      throw new Error(msg);
    }

    await get().log("info", "train", `Starting AutoML: target=${targetColumn || "(unsupervised)"}, problem=${problemType}`);

    let trainingRun: TrainingRun;
    try {
      const result = await trackTraining(() => api.startTrainingRun(pid, {
        dataset_id: datasetId,
        target_column: problemType === "clustering" ? null : targetColumn,
        problem_type: problemType,
        test_size: testSize,
        cv_folds: cvFolds,
        include_neural_network: options?.includeNeuralNetwork ?? true,
        dl_epochs: options?.dlEpochs ?? 20,
        force: options?.force ?? false,
        enable_optuna: options?.enableOptuna ?? false,
        optuna_trials: options?.optunaTrials ?? 8,
        custom_config: options?.customConfig,
      }), update => {
        if (generation === activeAuthGeneration) set(state => ({ trainingJobs: { ...state.trainingJobs, [pid]: update } }));
      });
      if (generation !== activeAuthGeneration) return;

      if (!result || !Array.isArray(result.models) || result.models.length === 0) {
        throw new Error("Backend training completed without returning any trained models.");
      }

      trainingRun = mapBackendRunToFrontend({ ...result, datasetId }, pid, datasetId);
    } catch (e: any) {
      await get().log("error", "train", `AutoML training failed: ${e?.message || e}`);
      throw e;
    }

    set(state => ({
      projects: state.projects.map(p =>
        p.id === pid
          ? {
              ...p,
              trainingRun,
              trainingRuns: [trainingRun, ...(p.trainingRuns || []).filter(r => r.id !== trainingRun.id)],
              explainability: p.explainability || {},
              stages: p.stages.map(s => s.id === "train" ? { ...s, status: "completed", completedAt: now() } : s),
              currentStage: p.currentStage === "train" ? "train" : p.currentStage,
              updatedAt: now(),
            }
          : p
      ),
    }));

    const updated = get().projects.find(p => p.id === pid);
    if (updated) await db.saveProject(updated);
    const best = trainingRun.models.find(m => m.isBest);
    await get().log("audit", "train", `Trained ${trainingRun.models.length} models. Best: ${best?.name || "none"} (${best?.testScore.toFixed(4) || "-"})`);
    await get().refreshInsights();
  },

  uploadVisionDataset: async (file) => {
    const pid = get().currentProjectId;
    if (!pid) return { success: false, error: "No active project" };
    const project = get().projects.find(p => p.id === pid);
    if (!project) return { success: false, error: "Project not found" };
    try {
      await ensureBackendProject(project);
      const res = await api.uploadVisionZip(pid, file);
      const ds = res.dataset;
      const prof = res.profile;
      const source: DataSource = {
        id: ds.id,
        projectId: pid,
        name: ds.name || file.name,
        format: "image_zip",
        modality: "vision",
        metadata: prof,
        fileSizeBytes: file.size,
        rowCount: ds.row_count,
        colCount: ds.col_count,
        uploadedAt: now(),
      };
      set(state => {
        const nextDeps = { ...state.backendDeployments };
        delete nextDeps[pid];
        return {
          backendDatasetIds: { ...state.backendDatasetIds, [pid]: ds.id },
          backendDeployments: nextDeps,
          projects: state.projects.map(p =>
            p.id === pid
              ? {
                  ...p,
                  source,
                  datasets: [...(p.datasets || []), source],
                  activeDatasetId: ds.id,
                  profile: undefined,
                  cleaning: undefined,
                  featureSteps: [],
                  trainingRun: undefined,
                  trainingRuns: [],
                  explainability: {},
                  deployments: [],
                  driftReports: [],
                  predictionLogs: [],
                  registeredModels: [],
                  auditLogs: [],
                  feedbacks: [],
                  biDashboards: [],
                  insights: [],
                  stages: createInitialStages().map(s =>
                    s.id === "source" ? { ...s, status: "completed", completedAt: now() } : s
                  ),
                  currentStage: "source",
                  updatedAt: now(),
                }
              : p
          ),
        };
      });
      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      await get().log("audit", "source", `Uploaded Vision image archive: ${prof.totalImages} images across ${prof.numClasses} classes`);
      return { success: true, profile: prof };
    } catch (e: any) {
      return { success: false, error: e?.message || String(e) };
    }
  },

  loadSampleVisionDataset: async (taskType = "classification") => {
    const pid = get().currentProjectId;
    if (!pid) return { success: false, error: "No active project" };
    const project = get().projects.find(p => p.id === pid);
    if (!project) return { success: false, error: "Project not found" };
    try {
      await ensureBackendProject(project);
      const res = await api.createSampleVisionDataset(pid, 16, taskType);
      const ds = res.dataset;
      const prof = res.profile;
      const source: DataSource = {
        id: ds.id,
        projectId: pid,
        name: ds.name,
        format: "image_zip",
        modality: "vision",
        metadata: prof,
        fileSizeBytes: 0,
        rowCount: ds.row_count,
        colCount: ds.col_count,
        uploadedAt: now(),
      };
      set(state => {
        const nextDeps = { ...state.backendDeployments };
        delete nextDeps[pid];
        return {
          backendDatasetIds: { ...state.backendDatasetIds, [pid]: ds.id },
          backendDeployments: nextDeps,
          projects: state.projects.map(p =>
            p.id === pid
              ? {
                  ...p,
                  source,
                  datasets: [...(p.datasets || []), source],
                  activeDatasetId: ds.id,
                  profile: undefined,
                  cleaning: undefined,
                  featureSteps: [],
                  trainingRun: undefined,
                  trainingRuns: [],
                  explainability: {},
                  deployments: [],
                  driftReports: [],
                  predictionLogs: [],
                  registeredModels: [],
                  auditLogs: [],
                  feedbacks: [],
                  biDashboards: [],
                  insights: [],
                  stages: createInitialStages().map(s =>
                    s.id === "source" ? { ...s, status: "completed", completedAt: now() } : s
                  ),
                  currentStage: "source",
                  updatedAt: now(),
                }
              : p
          ),
        };
      });
      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      await get().log("audit", "source", `Loaded Vision Defect Inspection sample (${prof.totalImages} images across ${prof.numClasses} classes)`);
      return { success: true, profile: prof };
    } catch (e: any) {
      return { success: false, error: e?.message || String(e) };
    }
  },

  runVisionTraining: async (options) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const generation = activeAuthGeneration;
    const project = get().projects.find(p => p.id === pid);
    const datasetId = resolveDatasetId(project, get().backendDatasetIds);
    if (!datasetId) throw new Error("Upload a Vision image ZIP or load the sample image dataset first.");

    await get().log("info", "train", "Starting PyTorch CNN Vision training job...");
    const result = await trackTraining(() => api.startVisionTraining(pid, {
      dataset_id: datasetId,
      epochs: options?.epochs ?? 10,
      image_size: options?.imageSize ?? 48,
      learning_rate: options?.learningRate ?? 0.003,
      test_size: options?.testSize ?? 0.2,
      architecture: options?.architecture ?? "compact_cnn",
      pretrained: options?.pretrained ?? true,
      task_type: options?.taskType ?? "classification",
    }), update => {
      if (generation === activeAuthGeneration) set(state => ({ trainingJobs: { ...state.trainingJobs, [pid]: update } }));
    });
    if (generation !== activeAuthGeneration) return;
    await get().refreshProjectDetail(pid);
    await get().log("audit", "train", `Completed PyTorch CNN training run ${result.id}`);
    await get().refreshInsights();
  },

  selectActiveTrainingRun: (runId: string) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    set(state => ({
      projects: state.projects.map(p => {
        if (p.id !== pid) return p;
        const found = (p.trainingRuns || []).find(r => r.id === runId);
        if (!found) return p;
        return {
          ...p,
          trainingRun: found,
        };
      }),
    }));
  },

  // ----------------------------------------------------------
  // INTERPRET: EXPLAINABILITY
  // ----------------------------------------------------------
  runExplainability: async (modelId, _modelKey, _problemType) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const project = get().projects.find(p => p.id === pid);
    if (!project?.trainingRun) {
      toast.error("No training run found. Train a model first.");
      return;
    }

    const model = project.trainingRun.models.find(m => m.id === modelId);
    if (!model) return;

    await get().log("info", "interpret", `Computing real SHAP and diagnostics for ${model.name}...`);

    try {
      const result: ExplainabilityResult = await api.explainModel(project.trainingRun.id, modelId);

      set(state => ({
        projects: state.projects.map(p =>
          p.id === pid
            ? {
                ...p,
                explainability: { ...p.explainability, [modelId]: result },
                stages: p.stages.map(s => s.id === "interpret" ? { ...s, status: "completed", completedAt: now() } : s),
                currentStage: p.currentStage === "interpret" ? "interpret" : p.currentStage,
                updatedAt: now(),
              }
            : p
        ),
      }));
      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      await get().log("audit", "interpret", `Computed real explainability for ${model.name}`);
      toast.success(`Explainability ready for ${model.name}`);
      await get().refreshInsights();
    } catch (e: any) {
      await get().log("error", "interpret", `Explainability failed: ${e?.message || e}`);
      toast.error(`Explainability failed: ${e?.message || e}`);
      throw e;
    }
  },

  // ----------------------------------------------------------
  // DEPLOY
  // ----------------------------------------------------------
  deployModel: async (modelId, stage = "production") => {
    const pid = get().currentProjectId;
    if (!pid) return null;
    const project = get().projects.find(p => p.id === pid);
    if (!project || !project.trainingRun) return null;
    const model = project.trainingRun.models.find(m => m.id === modelId);
    if (!model) return null;

    try {
      const result = await api.deployModel(pid, modelId, stage);

      const deployment: Deployment = {
        id: result.id,
        projectId: pid,
        modelId,
        modelName: model.name,
        version: result.version,
        stage: (result.stage || stage) as Deployment["stage"],
        endpoint: result.endpoint_path,
        status: "active",
        apiKey: result.api_key,
        curlExample: result.curl_example,
        createdAt: now(),
        schema: {
          input: (project.trainingRun.featureColumns || []).map(c => ({
            name: c,
            type: "number",
            required: true,
          })),
          output: [
            { name: "prediction", type: project.trainingRun.problemType === "classification" ? "string" : "number" },
            ...(project.trainingRun.problemType === "classification" ? [{ name: "confidence", type: "number" }] : []),
          ],
        },
        predictionCount: 0,
        latencyMsP50: 0,
        latencyMsP95: 0,
        latencyMsP99: 0,
      };

      set(state => ({
        backendDeployments: {
          ...state.backendDeployments,
          [pid]: [
            { id: result.id, apiKey: result.api_key, version: result.version, curlExample: result.curl_example },
            ...(state.backendDeployments[pid] || []),
          ],
        },
        projects: state.projects.map(p =>
          p.id === pid
            ? {
                ...p,
                deployments: [
                  deployment,
                  ...p.deployments.map(d =>
                    d.status === "active" && (d.stage || "production") === (result.stage || stage)
                      ? { ...d, status: "retired" as const }
                      : d
                  ),
                ],
                stages: p.stages.map(s => s.id === "deploy" ? { ...s, status: "completed", completedAt: now() } : s),
                currentStage: p.currentStage === "deploy" ? "deploy" : p.currentStage,
                updatedAt: now(),
              }
            : p
        ),
      }));

      await get().refreshProjectDetail();
      await get().log("audit", "deploy", `Deployed ${model.name} (${result.stage || stage}) as ${result.version}: ${result.endpoint_path}`);
      await get().refreshInsights();
      return deployment;
    } catch (e: any) {
      await get().log("error", "deploy", `Deployment failed: ${e?.message || e}`);
      toast.error(`Deployment failed: ${e?.message || e}`);
      return null;
    }
  },

  rollbackDeployment: async (deploymentId) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    try {
      await api.rollbackDeployment(pid, deploymentId);
    } catch (e: any) {
      await get().log("error", "deploy", `Backend rollback failed: ${e?.message || e}`);
      toast.error(`Rollback failed: ${e?.message || e}`);
      throw e;
    }
    set(state => ({
      projects: state.projects.map(p =>
        p.id === pid
          ? {
              ...p,
              deployments: p.deployments.map(d => d.id === deploymentId ? { ...d, status: "rolled_back" } : d),
              updatedAt: now(),
            }
          : p
      ),
    }));
    const updated = get().projects.find(p => p.id === pid);
    if (updated) await db.saveProject(updated);
    await get().log("audit", "deploy", `Rolled back deployment ${deploymentId}`);
  },

  predict: async (deploymentId, input, options) => {
    const pid = get().currentProjectId;
    if (!pid) return null;
    const project = get().projects.find(p => p.id === pid);
    if (!project) return null;

    // Look up the real API key from backend deployment tracking or persisted deployment metadata
    const backendDeps = get().backendDeployments[pid] || [];
    const trackedApiKey = backendDeps.find(d => d.id === deploymentId)?.apiKey;
    const persistedApiKey = project.deployments.find(d => d.id === deploymentId)?.apiKey;
    const apiKey = trackedApiKey || persistedApiKey;
    if (!apiKey) {
      const msg = "Backend deployment API key not found — re-deploy the model.";
      await get().log("error", "deploy", msg);
      throw new Error(msg);
    }

    try {
      // Call the real FastAPI prediction endpoint with API key auth (and optional Redis entity hydration)
      const result = await api.predict(deploymentId, apiKey, input, options);

      const log: PredictionLog = {
        id: result.prediction_id || uid("pred"),
        deploymentId,
        timestamp: now(),
        input,
        output: result.prediction,
        latencyMs: result.latency_ms,
        status: "success",
        probability: typeof result.probability === "number" ? result.probability : undefined,
        probabilities: result.probabilities || undefined,
        featureCacheHit: result.feature_cache_hit ?? null,
        featureLookupMs: result.feature_lookup_ms ?? null,
        hydratedFeaturesCount: result.hydrated_features_count ?? 0,
        featureBackend: result.feature_backend ?? null,
      };

      set(state => ({
        projects: state.projects.map(p => {
          if (p.id !== pid) return p;
          const updatedLogs = [log, ...p.predictionLogs].slice(0, 1000);
          const depLatencies = updatedLogs
            .filter(l => l.deploymentId === deploymentId)
            .map(l => l.latencyMs);
          const pct = computeLatencyPercentiles(depLatencies);
          return {
            ...p,
            predictionLogs: updatedLogs,
            deployments: p.deployments.map(d => d.id === deploymentId ? {
              ...d,
              predictionCount: d.predictionCount + 1,
              latencyMsP50: pct.p50,
              latencyMsP95: pct.p95,
              latencyMsP99: pct.p99,
            } : d),
            updatedAt: now(),
          };
        }),
      }));
      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      return log;
    } catch (e: any) {
      await get().log("error", "deploy", `Prediction failed: ${e?.message || e}`);
      throw e;
    }
  },

  predictVision: async (deploymentId, file) => {
    const pid = get().currentProjectId;
    if (!pid) return null;
    const project = get().projects.find(p => p.id === pid);
    if (!project) return null;

    const backendDeps = get().backendDeployments[pid] || [];
    const apiKey = backendDeps.find(d => d.id === deploymentId)?.apiKey
      || project.deployments.find(d => d.id === deploymentId)?.apiKey;
    if (!apiKey) {
      const msg = "Backend deployment API key not found — re-deploy the model.";
      await get().log("error", "deploy", msg);
      throw new Error(msg);
    }

    try {
      const res = await api.predictVisionImage(deploymentId, apiKey, file);
      const predLog: PredictionLog = {
        id: res.prediction_id || uid("vpred"),
        deploymentId,
        timestamp: now(),
        input: { filename: file.name, size: file.size },
        output: res.prediction,
        latencyMs: res.latency_ms,
        status: "success",
        probability: typeof res.probability === "number" ? res.probability : undefined,
        probabilities: res.probabilities || undefined,
        boxes: res.boxes,
        imageSize: res.image_size,
      };
      await get().refreshProjectDetail();
      await get().log("audit", "deploy", `Vision CNN predicted '${res.prediction}' (${(res.probability * 100).toFixed(1)}%)`);
      return predLog;
    } catch (e: any) {
      await get().log("error", "deploy", `Vision prediction failed: ${e?.message || e}`);
      throw e;
    }
  },

  submitFeedback: async (deploymentId, predictionLogId, actualValue) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    await api.submitPredictionFeedback(deploymentId, {
      prediction_log_id: predictionLogId,
      actual_value: actualValue,
      source: "ui",
    });
    await get().refreshProjectDetail();
    await get().log("audit", "monitor", `Recorded ground-truth feedback (${String(actualValue)}) on deployment ${deploymentId}`);
  },

  refreshProjectDetail: async (projectId) => {
    const pid = projectId ?? get().currentProjectId;
    if (!pid) return;
    const generation = activeAuthGeneration;
    const detail = await api.getProjectDetail(pid);
    if (generation !== activeAuthGeneration) return;
    const existing = get().projects.find(p => p.id === pid);
    const hydrated = hydrateBackendProject(detail, existing);
    const latestBackendDsId = detail.datasets?.[detail.datasets.length - 1]?.id;
    set(state => ({
      projects: state.projects.map(p => (p.id === pid ? hydrated : p)),
      backendDatasetIds: latestBackendDsId
        ? { ...state.backendDatasetIds, [pid]: latestBackendDsId }
        : state.backendDatasetIds,
      backendDeployments: {
        ...state.backendDeployments,
        [pid]: (detail.deployments || []).map(d => ({
          id: d.id,
          apiKey: d.api_key,
          version: d.version,
          curlExample: d.curl_example,
        })),
      },
    }));
  },

  registerModelVersion: async (modelArtifactId, registeredModelName, initialStage = "staging", notes) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    await api.registerModelVersion(pid, {
      model_artifact_id: modelArtifactId,
      registered_model_name: registeredModelName,
      initial_stage: initialStage,
      actor: "workspace-user",
      notes,
    });
    await get().refreshProjectDetail();
    await get().log("audit", "evolve", `Registered model artifact ${modelArtifactId} into Registry (${initialStage})`);
  },

  approveModelVersion: async (versionId, approved, notes) => {
    await api.approveModelVersion(versionId, { approved, actor: "workspace-reviewer", notes });
    await get().refreshProjectDetail();
    await get().log("audit", "evolve", `Model version ${versionId} ${approved ? "approved" : "rejected"}`);
  },

  promoteModelVersion: async (versionId, targetStage, force = false, reason) => {
    await api.promoteModelVersion(versionId, { target_stage: targetStage, actor: "workspace-user", force, reason });
    await get().refreshProjectDetail();
    await get().log("audit", "evolve", `Promoted model version ${versionId} to ${targetStage}`);
  },

  rollbackModelVersion: async (versionId, reason) => {
    await api.rollbackModelVersion(versionId, { actor: "workspace-user", reason });
    await get().refreshProjectDetail();
    await get().log("audit", "evolve", `Rolled back Production to model version ${versionId}`);
  },

  // ----------------------------------------------------------
  // MONITOR: DRIFT
  // ----------------------------------------------------------
  runDriftCheck: async (deploymentId) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const project = get().projects.find(p => p.id === pid);
    if (!project) return;

    await get().log("info", "monitor", "Computing real PSI and KS statistical drift report...");
    try {
      const result = await api.computeDrift(pid, deploymentId);
      const report = mapBackendDriftReport(result, project.profile?.rowCount || 0);

      set(state => ({
        projects: state.projects.map(p =>
          p.id === pid
            ? {
                ...p,
                driftReports: [report, ...p.driftReports],
                stages: p.stages.map(s => s.id === "monitor" ? { ...s, status: "completed", completedAt: now() } : s),
                currentStage: p.currentStage,
                updatedAt: now(),
              }
            : p
        ),
      }));
      const updated = get().projects.find(p => p.id === pid);
      if (updated) await db.saveProject(updated);
      await get().log("audit", "monitor", `Real PSI/KS drift check completed (${report.predictionDrift.driftLevel}). Score: ${report.overallDriftScore.toFixed(4)}.`);
      await get().refreshInsights();
    } catch (e: any) {
      await get().log("error", "monitor", `Drift check failed: ${e?.message || e}`);
      throw e;
    }
  },

  // ----------------------------------------------------------
  // EVOLVE: RETRAIN
  // ----------------------------------------------------------
  triggerRetrain: async () => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const project = get().projects.find(p => p.id === pid);
    if (!project || !project.trainingRun) return;

    const prevBest = project.trainingRun.models.find(m => m.isBest) || project.trainingRun.models[0];
    const prevReg = (project.registeredModels || [])[0];
    await get().log("info", "evolve", "Triggering model retraining...");
    if (project.trainingRun.problemType === "vision") {
      const prevArch = prevBest?.algorithm?.toLowerCase().includes("yolo")
        ? "yolo_detector"
        : prevBest?.algorithm?.toLowerCase().includes("resnet")
          ? "resnet18"
          : prevBest?.algorithm?.toLowerCase().includes("mobilenet")
            ? "mobilenet_v3_small"
            : "compact_cnn";
      await get().runVisionTraining({
        architecture: prevArch,
        taskType: prevArch === "yolo_detector" ? "object_detection" : "classification",
        testSize: project.trainingRun.testSize,
      });
    } else {
      await get().runAutoML(
        project.trainingRun.targetColumn,
        project.trainingRun.problemType,
        project.trainingRun.testSize,
        project.trainingRun.cvFolds,
        { force: true }
      );
    }
    const afterProj = get().projects.find(p => p.id === pid);
    const newBest = afterProj?.trainingRun?.models.find(m => m.isBest) || afterProj?.trainingRun?.models[0];
    if (prevBest && newBest) {
      const delta = (newBest.testScore - prevBest.testScore).toFixed(4);
      await get().log("audit", "evolve", `Retrained candidate ${newBest.name} (${newBest.testScore.toFixed(4)}, delta ${Number(delta) >= 0 ? "+" : ""}${delta} vs prior best ${prevBest.testScore.toFixed(4)})`);
    }
    if (prevReg && newBest) {
      try {
        await get().registerModelVersion(newBest.id, prevReg.name, "staging", "Auto-registered after retraining");
      } catch {
        // user can manually register/promote from Registry UI
      }
    }
    set(state => ({
      projects: state.projects.map(p =>
        p.id === pid
          ? {
              ...p,
              stages: p.stages.map(s => s.id === "evolve" ? { ...s, status: "completed", completedAt: now() } : s),
              updatedAt: now(),
            }
          : p
      ),
    }));
    const updated = get().projects.find(p => p.id === pid);
    if (updated) await db.saveProject(updated);
  },

  // ----------------------------------------------------------
  // CHAT ASSISTANT
  // ----------------------------------------------------------
  askAssistant: async (question) => {
    const pid = get().currentProjectId;
    if (!pid) return "No active project.";
    const project = get().projects.find(p => p.id === pid);
    if (!project) return "No project found.";

    const userMsg: ChatMessage = {
      id: uid("msg"),
      role: "user",
      content: question,
      timestamp: now(),
      context: { stage: project.currentStage, projectId: pid },
    };

    // Try LLM-based answer first
    let answer = "";
    try {
      const context = buildSafeStudioContext(project);
      const history = buildSafeStudioHistory(get().chatMessages[pid] || []);
      const data = await api.studioChat({
        question,
        context,
        history,
      });
      if (data?.response) {
        answer = data.response;
      }
    } catch (e: any) {
      console.error('LLM chat failed, falling back to rule-based:', e);
    }

    // Fallback to rule-based answer if LLM failed
    if (!answer) {
      answer = answerQuestion(question, project);
    }

    const assistantMsg: ChatMessage = {
      id: uid("msg"),
      role: "assistant",
      content: answer,
      timestamp: now() + 1,
      context: { stage: project.currentStage, projectId: pid },
    };

    set(state => ({
      chatMessages: {
        ...state.chatMessages,
        [pid]: [...(state.chatMessages[pid] || []), userMsg, assistantMsg],
      },
    }));

    await get().log("audit", "chat", `Q: ${question.slice(0, 80)}`);
    return answer;
  },

  // ----------------------------------------------------------
  // INSIGHTS
  // ----------------------------------------------------------
  refreshInsights: async () => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const project = get().projects.find(p => p.id === pid);
    if (!project) return;

    const newInsights = generateAllInsights(project);
    const now_ = now();

    // preserve insight status from old insights (accepted/dismissed)
    const oldById = new Map(project.insights.map(i => [`${i.stage}:${i.type}:${i.title}`, i]));

    const merged: AgentInsight[] = newInsights.map(ni => {
      const key = `${ni.stage}:${ni.type}:${ni.title}`;
      const old = oldById.get(key);
      return {
        ...ni,
        id: old?.id || uid("insight"),
        createdAt: old?.createdAt || now_,
        status: old?.status || "pending",
      };
    });

    set(state => ({
      projects: state.projects.map(p =>
        p.id === pid ? { ...p, insights: merged } : p
      ),
    }));
    const updated = get().projects.find(p => p.id === pid);
    if (updated) await db.saveProject(updated);
  },

  applyInsight: async (insightId) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    const project = get().projects.find(p => p.id === pid);
    if (!project) return;
    const insight = project.insights.find(i => i.id === insightId);
    if (!insight || !insight.suggestedAction) return;

    const action = insight.suggestedAction.action;
    const payload = insight.suggestedAction.payload || {};

    if (action === "navigate" && payload.stage) {
      get().navigateStage(payload.stage);
    } else if (action === "apply_cleaning" && payload.steps) {
      const steps: CleaningStep[] = payload.steps.map((s: any) => ({
        id: uid("step"),
        type: s.type,
        column: s.column,
        params: s.params || {},
        description: s.type.replace(/_/g, " "),
        reason: s.reason || "",
        appliedAt: 0,
        autoGenerated: true,
      }));
      await get().applyCleaning(steps);
    } else if (action === "apply_feature" && payload.steps) {
      const steps: FeatureStep[] = payload.steps.map((s: any) => ({
        id: uid("feat"),
        op: s.op,
        sourceColumns: s.sourceColumns,
        outputColumn: s.outputColumn,
        params: s.params || {},
        description: s.op,
        reason: s.reason || "",
        appliedAt: 0,
        autoGenerated: true,
      }));
      await get().applyFeatureSteps(steps);
    } else if (action === "auto_clean") {
      await get().autoClean();
    } else if (action === "deploy" && payload.modelId) {
      await get().deployModel(payload.modelId);
    } else if (action === "run_drift_check") {
      const pid2 = get().currentProjectId;
      const project2 = pid2 ? get().projects.find(p => p.id === pid2) : undefined;
      const dep = project2?.deployments.find(d => d.status === "active");
      if (!dep) {
        throw new Error("No active deployment found to run drift check.");
      }
      await get().runDriftCheck(dep.id, payload.level || "medium");
    }

    // mark as applied only after the action succeeds
    set(state => ({
      projects: state.projects.map(p =>
        p.id === pid
          ? {
              ...p,
              insights: p.insights.map(i => i.id === insightId ? { ...i, status: "applied" } : i),
            }
          : p
      ),
    }));

    const updated = get().projects.find(p => p.id === pid);
    if (updated) await db.saveProject(updated);
    await get().log("audit", "agent", `Applied insight: ${insight.title}`);
  },

  dismissInsight: async (insightId) => {
    const pid = get().currentProjectId;
    if (!pid) return;
    set(state => ({
      projects: state.projects.map(p =>
        p.id === pid
          ? {
              ...p,
              insights: p.insights.map(i => i.id === insightId ? { ...i, status: "dismissed" } : i),
            }
          : p
      ),
    }));
    const updated = get().projects.find(p => p.id === pid);
    if (updated) await db.saveProject(updated);
  },

  // ----------------------------------------------------------
  // CHARTS
  // ----------------------------------------------------------
  computeChart: async (chartType, params) => {
    const pid = get().currentProjectId;
    const project = pid ? get().projects.find(p => p.id === pid) : null;
    if (!project?.profile) return null;

    const profile = project.profile;
    const col = params?.column;

    // ------ SUMMARY STATS (pandas-describe equivalent) ------
    if (chartType === "summary_stats") {
      const numericCols = profile.columns.filter((c: any) =>
        c.type === "integer" || c.type === "float"
      );
      const stats = numericCols.map((c: any) => ({
        column: c.name,
        count: c.nonNull ?? (profile.rowCount - (c.nullCount ?? 0)),
        mean: c.mean ?? null,
        std: c.std ?? null,
        min: c.min ?? null,
        q25: c.q25 ?? null,
        median: c.median ?? null,
        q75: c.q75 ?? null,
        max: c.max ?? null,
      }));
      return { stats };
    }

    // ------ CATEGORICAL SUMMARY ------
    if (chartType === "categorical_summary") {
      const catCols = profile.columns.filter((c: any) =>
        c.type === "categorical" || c.type === "text" || c.type === "boolean"
      );
      const categorical = catCols.map((c: any) => ({
        column: c.name,
        unique: c.uniqueCount ?? 0,
        topValues: (c.topValues || []).slice(0, 5),
      }));
      return { categorical };
    }

    // ------ HISTOGRAM / DISTRIBUTION ------
    if (chartType === "histogram" || chartType === "distribution") {
      const colProfile = profile.columns.find((c: any) => c.name === col);
      if (!colProfile) return null;
      if (colProfile.histogram?.bins && colProfile.histogram?.counts) {
        return {
          preBinned: true,
          bins: colProfile.histogram.bins.map(Number),
          counts: colProfile.histogram.counts.map(Number),
        };
      }
      return { error: `No histogram computed for "${col}". Re-run profiling to compute real bin counts.` };
    }

    // ------ BAR / CATEGORICAL CHART ------
    if (chartType === "bar" || chartType === "categorical") {
      const colProfile = profile.columns.find((c: any) => c.name === col);
      if (!colProfile) return null;
      if (colProfile.topValues && colProfile.topValues.length > 0) {
        return {
          labels: colProfile.topValues.map((v: any) => String(v.value)),
          values: colProfile.topValues.map((v: any) => Number(v.count)),
        };
      }
      if (colProfile.valueCounts && Object.keys(colProfile.valueCounts).length > 0) {
        const entries = Object.entries(colProfile.valueCounts) as [string, number][];
        return {
          labels: entries.map(([k]) => k),
          values: entries.map(([, v]) => Number(v)),
        };
      }

      // Query preview rows only as real backup if topValues absent (never synthesize 50/50 split)
      try {
        if (pid) {
          const datasetId = resolveDatasetId(project, get().backendDatasetIds);
          if (datasetId) {
            const preview = await api.getDatasetPreview(datasetId, 500);
            if (preview && preview.rows && preview.rows.length > 0) {
              const counts: Record<string, number> = {};
              preview.rows.forEach(r => {
                if (r[col] !== undefined && r[col] !== null) {
                  const val = String(r[col]);
                  counts[val] = (counts[val] || 0) + 1;
                }
              });
              const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 15);
              if (sorted.length > 0) {
                return {
                  labels: sorted.map(([k]) => k),
                  values: sorted.map(([, v]) => v),
                };
              }
            }
          }
        }
      } catch (e) {
        console.error("Error fetching categorical counts:", e);
      }

      return { error: `No category counts available for "${col}".` };
    }

    // ------ TIME SERIES CHART ------
    if (chartType === "time_series") {
      const { dateColumn, valueColumn } = params || {};
      if (!dateColumn || !valueColumn) return null;
      try {
        if (!pid) return null;
        const datasetId = resolveDatasetId(project, get().backendDatasetIds);
        if (!datasetId) return { error: "Dataset not uploaded" };
        return await api.getTimeSeries(datasetId, dateColumn, valueColumn);
      } catch (e: any) {
        return { error: e?.message || "Failed to compute time series" };
      }
    }

    // ------ CORRELATION HEATMAP ------
    if (chartType === "correlation") {
      const rawCorr = profile.correlations;
      if (!rawCorr || !Array.isArray(rawCorr) || rawCorr.length === 0) return null;
      const colSet = new Set<string>();
      rawCorr.forEach((c: any) => { colSet.add(c.x); colSet.add(c.y); });
      const cols = Array.from(colSet);
      const matrix = cols.map((cx) =>
        cols.map((cy) => {
          if (cx === cy) return 1;
          const pair = rawCorr.find((c: any) =>
            (c.x === cx && c.y === cy) || (c.x === cy && c.y === cx)
          );
          return pair ? pair.value : 0;
        })
      );
      return { columns: cols, matrix };
    }

    // ------ MISSING VALUES ------
    if (chartType === "missing") {
      return profile.columns
        .filter((c: any) => (c.nullCount ?? c.missingCount ?? 0) > 0)
        .map((c: any) => ({
          name: c.name,
          missing: c.nullCount ?? c.missingCount ?? 0,
          pct: ((c.nullPct ?? c.missingPct ?? 0) * 100),
        }));
    }

    return null;
  },

  generatePythonCode: async (_prompt) => {
    // Python code export is now handled by the backend export endpoint
    // Use exportPythonScript() for the full standalone script
    return "# Use 'Export Python Script' button to download the full pipeline code.";
  },

  exportPythonScript: async () => {
    const pid = get().currentProjectId;
    if (!pid) { toast.error("No active project"); return; }
    let url: string | null = null;
    try {
      const blob = await api.exportPythonScript(pid);
      const project = get().projects.find(p => p.id === pid);
      const filename = `autosage_pipeline_${(project?.name || "project").toLowerCase().replace(/\s+/g, "_")}.py`;
      url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      toast.success(`Exported ${filename}`);
      await get().log("audit", "export", `Exported Python pipeline script: ${filename}`);
    } catch (e: any) {
      toast.error(`Export failed: ${e?.message || e}`);
    } finally {
      if (url) {
        const toRevoke = url;
        setTimeout(() => URL.revokeObjectURL(toRevoke), 1000);
      }
    }
  },

  exportModelOnnx: async (artifactId) => {
    let url: string | null = null;
    try {
      const blob = await api.exportModelOnnx(artifactId, false);
      const filename = `autosage_model_${artifactId.slice(0, 8)}.onnx`;
      url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      toast.success(`Exported ${filename}`);
      await get().log("audit", "export", `Exported ONNX runtime model: ${filename}`);
    } catch (e: any) {
      toast.error(`ONNX export failed: ${e?.message || e}`);
    } finally {
      if (url) {
        const toRevoke = url;
        setTimeout(() => URL.revokeObjectURL(toRevoke), 1000);
      }
    }
  },
}));

// ============================================================
// HELPERS
// ============================================================

function nextStage(current: StageId): StageId {
  const idx = STAGE_ORDER.indexOf(current);
  if (idx < 0 || idx >= STAGE_ORDER.length - 1) return current;
  return STAGE_ORDER[idx + 1];
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export { STAGE_ORDER, STAGE_NAMES };
