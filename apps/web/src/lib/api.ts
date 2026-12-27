import type {
  AlertChannelRecord,
  BatchPredictionResponse,
  CustomTrainingConfig,
  DatasetProfile,
  ExplainabilityResult,
  FederatedJoinCompileRequest,
  OnlineFeatureViewRecord,
  PipelineRunRecord,
  ProjectLineage,
  VisualJoinCompileRequest,
} from "./types";

export function getApiBase(): string {
  if (process.env.NEXT_PUBLIC_EMBEDDED_UI === "1") {
    return "";
  }
  const configured = (process.env.NEXT_PUBLIC_API_URL || "").trim().replace(/\/$/, "");
  if (configured && configured !== "__SAME_ORIGIN__") return configured;
  if (typeof window !== "undefined") {
    return window.location.port === "3000" ? "http://localhost:8000" : "";
  }
  return "http://localhost:8000";
}

const TOKEN_STORAGE_KEY = "autosage_access_token";

export function getAuthToken(): string | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setAuthToken(token: string | null): void {
  if (typeof window === "undefined") return;
  try {
    if (token) window.localStorage.setItem(TOKEN_STORAGE_KEY, token);
    else window.localStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // ignore
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers || {});
  if (!headers.has("Authorization")) {
    const token = getAuthToken();
    if (token) headers.set("Authorization", `Bearer ${token}`);
  }
  const res = await fetch(`${getApiBase()}${path}`, { ...init, headers });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3000);
    const res = await fetch(`${getApiBase()}/health`, { signal: controller.signal });
    clearTimeout(timer);
    if (!res.ok) return false;
    const data = await res.json();
    return data?.status === "ok";
  } catch {
    return false;
  }
}

export interface BackendProject {
  id: string;
  name: string;
  description?: string | null;
  current_stage: string;
  created_at: string;
  updated_at: string;
}

export interface BackendProjectDetail {
  project: BackendProject;
  datasets: Array<{
    id: string;
    project_id: string;
    name: string;
    original_filename: string;
    format: string;
    stage: string;
    modality?: string;
    metadata?: Record<string, any> | null;
    file_size_bytes: number;
    row_count: number;
    col_count: number;
    profile?: DatasetProfile | null;
    cleaning_log?: { steps?: any[]; log?: string[] } | null;
    created_at: string;
  }>;
  training_runs: Array<{
    id: string;
    projectId: string;
    datasetId: string;
    problemType: string;
    targetColumn: string;
    featureColumns: string[];
    testSize: number;
    cvFolds: number;
    status: string;
    error?: string | null;
    durationMs?: number;
    cacheHit?: boolean;
    cacheKey?: string | null;
    params?: Record<string, any>;
    envSnapshot?: Record<string, any>;
    mlflowRunId?: string | null;
    bestModelId?: string | null;
    leaderboard: Array<{ name: string; score: number; metric: string }>;
    startedAt?: string | null;
    completedAt?: string | null;
    models: any[];
  }>;
  deployments: Array<{
    id: string;
    project_id: string;
    model_artifact_id: string;
    version: string;
    stage?: string;
    model_version_id?: string | null;
    status: string;
    api_key: string;
    endpoint_path: string;
    feature_columns: string[];
    target_column?: string | null;
    problem_type?: string | null;
    total_predictions: number;
    avg_latency_ms: number;
    feature_view_id?: string | null;
    entity_key_column?: string | null;
    created_at: string;
    curl_example: string;
  }>;
  drift_reports: any[];
  prediction_logs: any[];
  registered_models?: any[];
  audit_logs?: any[];
  feedbacks?: any[];
  bi_dashboards?: any[];
}

export async function listProjects(): Promise<BackendProject[]> {
  return requestJson<BackendProject[]>("/api/v1/projects");
}

export async function createProject(
  name: string,
  description?: string,
  id?: string
): Promise<BackendProject> {
  return requestJson<BackendProject>("/api/v1/projects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, description, id }),
  });
}

export async function getProjectDetail(projectId: string): Promise<BackendProjectDetail> {
  return requestJson<BackendProjectDetail>(`/api/v1/projects/${encodeURIComponent(projectId)}`);
}

export async function updateProject(
  projectId: string,
  patch: { name?: string; description?: string; current_stage?: string }
): Promise<BackendProject> {
  return requestJson<BackendProject>(`/api/v1/projects/${encodeURIComponent(projectId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function deleteProject(projectId: string): Promise<{ deleted: boolean; id: string }> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}`, {
    method: "DELETE",
  });
}

export interface UploadDatasetResponse {
  id: string;
  project_id: string;
  name: string;
  original_filename: string;
  format: string;
  stage: string;
  file_size_bytes: number;
  row_count: number;
  col_count: number;
  created_at: string;
}

export async function uploadDataset(file: File, projectId: string): Promise<UploadDatasetResponse> {
  const form = new FormData();
  form.append("project_id", projectId);
  form.append("file", file);
  return requestJson<UploadDatasetResponse>("/api/v1/datasets/upload", {
    method: "POST",
    body: form,
  });
}

export async function profileDataset(datasetId: string, force = false): Promise<DatasetProfile> {
  const qs = force ? "?force=true" : "";
  return requestJson<DatasetProfile>(`/api/v1/datasets/${encodeURIComponent(datasetId)}/profile${qs}`, {
    method: "POST",
  });
}

export async function getDatasetPreview(
  datasetId: string,
  maxRows = 50
): Promise<{ columns: string[]; rows: Record<string, any>[]; total_rows: number }> {
  return requestJson(`/api/v1/datasets/${encodeURIComponent(datasetId)}/preview?max_rows=${maxRows}`);
}

export interface CleaningResponse {
  success: boolean;
  before_row_count: number;
  after_row_count: number;
  before_col_count: number;
  after_col_count: number;
  before_quality: number;
  after_quality: number;
  log: string[];
  clean_dataset_id: string;
  profile?: DatasetProfile | null;
}

export interface FeatureEngineeringResponse {
  success: boolean;
  dataset_id: string;
  before_row_count: number;
  after_row_count: number;
  before_col_count: number;
  after_col_count: number;
  log: string[];
  profile?: DatasetProfile | null;
}

export async function cleanDataset(
  datasetId: string,
  steps: Array<{ type: string; column?: string; params: Record<string, any> }>
): Promise<CleaningResponse> {
  return requestJson<CleaningResponse>(`/api/v1/datasets/${encodeURIComponent(datasetId)}/clean`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ steps }),
  });
}

export interface ApprovedTypeConversionInput {
  column: string;
  target_type: "integer" | "float" | "boolean" | "datetime" | "string";
  date_format?: string | null;
  dayfirst?: boolean | null;
  on_error?: "fail" | "null";
}

export interface ApproveTypeConversionsResponse {
  success: boolean;
  dataset_id: string;
  converted_columns: string[];
  log: string[];
  profile: DatasetProfile;
}

export async function approveDatasetTypes(
  datasetId: string,
  conversions: ApprovedTypeConversionInput[]
): Promise<ApproveTypeConversionsResponse> {
  return requestJson<ApproveTypeConversionsResponse>(
    `/api/v1/datasets/${encodeURIComponent(datasetId)}/approve-types`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversions }),
    }
  );
}

export async function getAutoCleanSteps(
  datasetId: string
): Promise<{ steps: Array<{ type: string; column?: string; params?: Record<string, any>; reason?: string; preselected?: boolean }>; count: number }> {
  return requestJson(`/api/v1/datasets/${encodeURIComponent(datasetId)}/auto-clean-steps`);
}

export async function applyFeatureSteps(
  datasetId: string,
  steps: Array<{ op: string; sourceColumns: string[]; outputColumn: string; params: Record<string, any> }>
): Promise<FeatureEngineeringResponse> {
  return requestJson<FeatureEngineeringResponse>(
    `/api/v1/datasets/${encodeURIComponent(datasetId)}/features`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ steps }),
    }
  );
}

export async function getTimeSeries(
  datasetId: string,
  dateColumn: string,
  valueColumn: string
): Promise<{ dates: string[]; values: Array<number | null> }> {
  const qs = new URLSearchParams({
    date_column: dateColumn,
    value_column: valueColumn,
  });
  return requestJson(`/api/v1/datasets/${encodeURIComponent(datasetId)}/time-series?${qs.toString()}`);
}

export async function startTrainingRun(
  projectId: string,
  payload: {
    dataset_id: string;
    target_column?: string | null;
    problem_type: string;
    test_size: number;
    cv_folds: number;
    feature_columns?: string[];
    include_neural_network?: boolean;
    dl_epochs?: number;
    force?: boolean;
    enable_optuna?: boolean;
    optuna_trials?: number;
    custom_config?: CustomTrainingConfig;
  }
): Promise<any> {
  return requestJson(`/api/v1/training/${encodeURIComponent(projectId)}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function getTrainingRun(runId: string): Promise<any> {
  return requestJson(`/api/v1/training/runs/${encodeURIComponent(runId)}`);
}

export async function explainModel(
  runId: string,
  modelId: string
): Promise<ExplainabilityResult> {
  return requestJson<ExplainabilityResult>(
    `/api/v1/training/runs/${encodeURIComponent(runId)}/models/${encodeURIComponent(modelId)}/explain`,
    { method: "POST" }
  );
}

export interface DeployModelResponse {
  id: string;
  project_id: string;
  version: string;
  stage?: "staging" | "production";
  status: string;
  api_key: string;
  endpoint_path: string;
  created_at: string;
  curl_example: string;
}

export async function deployModel(
  projectId: string,
  modelArtifactId: string,
  stage: "staging" | "production" = "production"
): Promise<DeployModelResponse> {
  return requestJson<DeployModelResponse>(`/api/v1/projects/${encodeURIComponent(projectId)}/deploy`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_artifact_id: modelArtifactId, stage }),
  });
}

export async function rollbackDeployment(projectId: string, deploymentId: string): Promise<any> {
  return requestJson(
    `/api/v1/projects/${encodeURIComponent(projectId)}/deployments/${encodeURIComponent(deploymentId)}/rollback`,
    { method: "POST" }
  );
}

export async function predict(
  deploymentId: string,
  apiKey: string,
  features: Record<string, any>,
  options?: { entityId?: string; featureViewId?: string }
): Promise<{
  deployment_id: string;
  prediction_id?: string;
  model_version?: string;
  stage?: string;
  prediction: any;
  probability?: number;
  probabilities?: Record<string, number>;
  latency_ms: number;
  timestamp: string;
  feature_cache_hit?: boolean | null;
  feature_lookup_ms?: number | null;
  hydrated_features_count?: number;
  feature_backend?: string | null;
}> {
  return requestJson(`/api/v1/predict/${encodeURIComponent(deploymentId)}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      features,
      ...(options?.entityId ? { entity_id: options.entityId } : {}),
      ...(options?.featureViewId ? { feature_view_id: options.featureViewId } : {}),
    }),
  });
}

export async function submitPredictionFeedback(
  deploymentId: string,
  payload: { prediction_log_id?: string | null; actual_value: any; source?: "ui" | "sdk" | "api" }
): Promise<any> {
  return requestJson(`/api/v1/deployments/${encodeURIComponent(deploymentId)}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function getProjectRegistry(projectId: string): Promise<any> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/registry`);
}

export async function registerModelVersion(
  projectId: string,
  payload: {
    model_artifact_id: string;
    registered_model_name?: string;
    description?: string;
    initial_stage?: "draft" | "staging";
    actor?: string;
    notes?: string;
  }
): Promise<any> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/registry/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function approveModelVersion(
  versionId: string,
  payload: { approved: boolean; actor?: string; notes?: string }
): Promise<any> {
  return requestJson(`/api/v1/registry/versions/${encodeURIComponent(versionId)}/approve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function promoteModelVersion(
  versionId: string,
  payload: { target_stage: "draft" | "staging" | "production" | "archived"; actor?: string; force?: boolean; reason?: string }
): Promise<any> {
  return requestJson(`/api/v1/registry/versions/${encodeURIComponent(versionId)}/promote`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function rollbackModelVersion(
  versionId: string,
  payload?: { target_stage?: "production"; actor?: string; reason?: string }
): Promise<any> {
  return requestJson(`/api/v1/registry/versions/${encodeURIComponent(versionId)}/rollback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_stage: "production", ...payload }),
  });
}

export async function computeDrift(projectId: string, deploymentId: string): Promise<any> {
  return requestJson(
    `/api/v1/projects/${encodeURIComponent(projectId)}/deployments/${encodeURIComponent(deploymentId)}/drift`,
    { method: "POST" }
  );
}

export async function exportPythonScript(projectId: string): Promise<Blob> {
  const token = getAuthToken();
  const headers: Record<string, string> = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`${getApiBase()}/api/v1/export/projects/${encodeURIComponent(projectId)}/python`, { headers });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return await res.blob();
}

export async function exportModelOnnx(artifactId: string, bundle = false): Promise<Blob> {
  const token = getAuthToken();
  const headers: Record<string, string> = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(
    `${getApiBase()}/api/v1/export/models/${encodeURIComponent(artifactId)}/onnx?bundle=${bundle ? "true" : "false"}`,
    { headers }
  );
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return await res.blob();
}

export async function runBIQuery(
  datasetId: string,
  query: {
    group_by: string[];
    aggregations: Array<{ column: string; func: "count" | "sum" | "avg" | "min" | "max"; alias?: string }>;
    filters: Array<{ column: string; op: "eq" | "in" | "range" | "gte" | "lte"; value: any }>;
    order_by?: string;
    order_dir?: "asc" | "desc";
    limit?: number;
  }
): Promise<{ columns: string[]; rows: Record<string, any>[]; totalRows: number; filteredRows: number }> {
  return requestJson(`/api/v1/datasets/${encodeURIComponent(datasetId)}/bi-query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(query),
  });
}

export async function joinDatasets(
  projectId: string,
  payload: {
    left_dataset_id: string;
    right_dataset_id: string;
    left_key: string;
    right_key: string;
    join_type: "inner" | "left" | "right" | "outer";
    output_name?: string;
  }
): Promise<any> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/datasets/join`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function saveBIDashboard(
  projectId: string,
  payload: { id?: string; name: string; description?: string; layout: Record<string, any> }
): Promise<any> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/dashboards`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function deleteBIDashboard(dashboardId: string): Promise<any> {
  return requestJson(`/api/v1/dashboards/${encodeURIComponent(dashboardId)}`, {
    method: "DELETE",
  });
}

export async function uploadVisionZip(projectId: string, file: File): Promise<any> {
  const form = new FormData();
  form.append("file", file);
  return requestJson(`/api/v1/vision/${encodeURIComponent(projectId)}/datasets/upload-zip`, {
    method: "POST",
    body: form,
  });
}

export async function createSampleVisionDataset(
  projectId: string,
  samplesPerClass = 16,
  taskType: "classification" | "object_detection" = "classification"
): Promise<any> {
  return requestJson(
    `/api/v1/vision/${encodeURIComponent(projectId)}/datasets/sample?samples_per_class=${samplesPerClass}&task_type=${taskType}`,
    { method: "POST" }
  );
}

export async function previewVisionDataset(datasetId: string): Promise<any> {
  return requestJson(`/api/v1/vision/datasets/${encodeURIComponent(datasetId)}/preview`);
}

export async function startVisionTraining(
  projectId: string,
  payload: {
    dataset_id: string;
    epochs?: number;
    image_size?: number;
    learning_rate?: number;
    test_size?: number;
    architecture?: "compact_cnn" | "resnet18" | "mobilenet_v3_small" | "yolo_detector";
    pretrained?: boolean;
    task_type?: "classification" | "object_detection";
  }
): Promise<any> {
  return requestJson(`/api/v1/vision/${encodeURIComponent(projectId)}/train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function predictVisionImage(
  deploymentId: string,
  apiKey: string,
  file: File
): Promise<{
  deployment_id: string;
  prediction_id?: string;
  prediction: string;
  probability: number;
  probabilities: Record<string, number>;
  boxes?: Array<{ label: string; confidence: number; bbox: number[]; bbox_norm?: number[] }>;
  image_size?: [number, number];
  latency_ms: number;
  timestamp: string;
}> {
  const form = new FormData();
  form.append("file", file);
  return requestJson(`/api/v1/vision/predict/${encodeURIComponent(deploymentId)}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${apiKey}` },
    body: form,
  });
}

export async function fetchProjectLineage(projectId: string): Promise<ProjectLineage> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/lineage`);
}

export async function fetchProjectPipelines(projectId: string): Promise<PipelineRunRecord[]> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/pipelines`);
}

export async function predictDeploymentBatch(
  deploymentId: string,
  apiKey: string,
  records: Record<string, unknown>[]
): Promise<BatchPredictionResponse> {
  return requestJson(`/api/v1/predict/${encodeURIComponent(deploymentId)}/batch`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({ records }),
  });
}

export async function predictVisionBatch(
  deploymentId: string,
  apiKey: string,
  files: File[]
): Promise<BatchPredictionResponse> {
  const form = new FormData();
  for (const f of files) {
    form.append("files", f);
  }
  return requestJson(`/api/v1/vision/predict/${encodeURIComponent(deploymentId)}/batch`, {
    method: "POST",
    headers: { Authorization: `Bearer ${apiKey}` },
    body: form,
  });
}

// ============================================================
// AUTH, RBAC, ORGS & BILLING (Tasks 3.1 & 3.2)
// ============================================================

export async function authRegister(payload: {
  email: string;
  password: string;
  name?: string;
  org_name?: string;
}): Promise<any> {
  return requestJson("/api/v1/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function authLogin(payload: { email: string; password: string }): Promise<any> {
  return requestJson("/api/v1/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function authMe(): Promise<any> {
  return requestJson("/api/v1/auth/me");
}

export async function rotatePersonalApiKey(): Promise<{ api_key: string; user_id: string }> {
  return requestJson("/api/v1/auth/api-key/rotate", { method: "POST" });
}

export async function inviteOrgMember(payload: { email: string; role: string; name?: string }): Promise<any> {
  return requestJson("/api/v1/auth/orgs/invite", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function acceptOrgInvite(payload: { token: string; password?: string; name?: string }): Promise<any> {
  return requestJson("/api/v1/auth/orgs/invitations/accept", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function switchOrg(orgId: string): Promise<any> {
  return requestJson("/api/v1/auth/orgs/switch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ org_id: orgId }),
  });
}

export async function listBillingPlans(): Promise<any[]> {
  return requestJson("/api/v1/billing/plans");
}

export async function getBillingUsage(): Promise<any> {
  return requestJson("/api/v1/billing/usage");
}

export async function upgradeOrgPlan(planId: "free" | "pro" | "enterprise"): Promise<any> {
  return requestJson("/api/v1/billing/upgrade", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ plan_id: planId, provider: "manual" }),
  });
}

export async function createBillingCheckout(planId: "free" | "pro" | "enterprise", provider: "stripe" | "lemonsqueezy" = "stripe"): Promise<any> {
  return requestJson("/api/v1/billing/checkout", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ plan_id: planId, provider }),
  });
}

// ============================================================
// EXTERNAL DATA CONNECTORS & SCHEDULER (Tasks 3.3 & 3.4)
// ============================================================

export async function listConnectors(projectId: string): Promise<any[]> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/connectors`);
}

export async function createConnector(
  projectId: string,
  payload: { name: string; connector_type: string; config: Record<string, any>; test_before_save?: boolean }
): Promise<any> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/connectors`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function listConnectorTables(connectionId: string): Promise<{ tables: string[] }> {
  return requestJson(`/api/v1/connectors/${encodeURIComponent(connectionId)}/tables`);
}

export async function previewConnector(connectionId: string, sqlOrTable: string, limit = 50): Promise<any> {
  return requestJson(`/api/v1/connectors/${encodeURIComponent(connectionId)}/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sql_or_table: sqlOrTable, limit }),
  });
}

export async function importConnector(connectionId: string, sqlOrTable: string, datasetName?: string): Promise<any> {
  return requestJson(`/api/v1/connectors/${encodeURIComponent(connectionId)}/import`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sql_or_table: sqlOrTable, dataset_name: datasetName }),
  });
}

export async function deleteConnector(connectionId: string): Promise<any> {
  return requestJson(`/api/v1/connectors/${encodeURIComponent(connectionId)}`, { method: "DELETE" });
}

export async function listSchedules(projectId: string): Promise<any[]> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/schedules`);
}

export async function createSchedule(
  projectId: string,
  payload: { name: string; deployment_id?: string; dataset_id?: string; interval_minutes: number; psi_threshold: number; auto_register_staging?: boolean }
): Promise<any> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/schedules`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function updateSchedule(jobId: string, patch: { enabled?: boolean; psi_threshold?: number; interval_minutes?: number }): Promise<any> {
  return requestJson(`/api/v1/schedules/${encodeURIComponent(jobId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function runScheduleNow(jobId: string): Promise<any> {
  return requestJson(`/api/v1/schedules/${encodeURIComponent(jobId)}/run-now`, { method: "POST" });
}

export async function deleteSchedule(jobId: string): Promise<any> {
  return requestJson(`/api/v1/schedules/${encodeURIComponent(jobId)}`, { method: "DELETE" });
}

// ============================================================
// LLM OPS GATEWAY, COST INTELLIGENCE, AI SECURITY & EVALS (Tasks 4.2 & 4.3)
// ============================================================

export async function llmChatCompletion(payload: {
  provider: string;
  model: string;
  messages: Array<{ role: string; content: string }>;
  project_id?: string;
  project_tag?: string;
  redact_pii?: boolean;
  block_injections?: boolean;
  simulate_if_unconfigured?: boolean;
}): Promise<any> {
  return requestJson("/api/v1/llm/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function getLlmAnalytics(projectId?: string): Promise<any> {
  const qs = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
  return requestJson(`/api/v1/llm/analytics${qs}`);
}

export async function getLlmBudget(): Promise<any> {
  return requestJson("/api/v1/llm/budget");
}

export async function updateLlmBudget(payload: {
  monthly_budget_usd: number;
  alert_threshold_pct: number;
  hard_cap_enabled: boolean;
}): Promise<any> {
  return requestJson("/api/v1/llm/budget", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function listProviderKeys(): Promise<any[]> {
  return requestJson("/api/v1/llm/keys");
}

export async function upsertProviderKey(payload: {
  provider: string;
  api_key: string;
  base_url?: string;
  default_model?: string;
}): Promise<any> {
  return requestJson("/api/v1/llm/keys", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function scanAiSecurity(payload: { text: string; redact_pii?: boolean; scan_injection?: boolean }): Promise<any> {
  return requestJson("/api/v1/llm/security/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function runLlmEval(payload: {
  name: string;
  project_id?: string;
  provider: string;
  model: string;
  cases: Array<{ prompt: string; expected_output: string; reference_context?: string; actual_output?: string }>;
  use_gateway?: boolean;
}): Promise<any> {
  return requestJson("/api/v1/llm/evals/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function listLlmEvals(projectId?: string): Promise<any[]> {
  const qs = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
  return requestJson(`/api/v1/llm/evals${qs}`);
}

// ============================================================
// PHASE A & B: ALERTS, VISUAL SQL JOIN & LOW-CODE SERVING
// ============================================================

export async function compileVisualJoin(payload: VisualJoinCompileRequest): Promise<any> {
  return requestJson("/api/v1/datasets/compile-visual-join", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function updateDeploymentPostProcessing(
  deploymentId: string,
  payload: { decision_threshold?: number | null; label_map?: Record<string, any> | null }
): Promise<any> {
  return requestJson(`/api/v1/deployments/${encodeURIComponent(deploymentId)}/post-processing`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function listAlertChannels(projectId?: string): Promise<AlertChannelRecord[]> {
  const qs = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
  return requestJson(`/api/v1/alerts/channels${qs}`);
}

export async function createAlertChannel(payload: {
  name: string;
  channel_type: "slack" | "discord" | "webhook";
  webhook_url: string;
  project_id?: string;
  events?: string[];
  enabled?: boolean;
}): Promise<AlertChannelRecord> {
  return requestJson("/api/v1/alerts/channels", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function testAlertChannel(channelId: string): Promise<{ sent: boolean; status_code?: number; error?: string }> {
  return requestJson(`/api/v1/alerts/channels/${encodeURIComponent(channelId)}/test`, {
    method: "POST",
  });
}

export async function deleteAlertChannel(channelId: string): Promise<{ deleted: boolean; id: string }> {
  return requestJson(`/api/v1/alerts/channels/${encodeURIComponent(channelId)}`, {
    method: "DELETE",
  });
}

// ============================================================
// PHASE C: CROSS-DB FEDERATION (DUCKDB ATTACH) & REDIS FEATURE STORE
// ============================================================

export async function getFederationSources(projectId: string): Promise<{
  datasets: Array<{ id: string; name: string; stage: string; rowCount: number; columns: string[] }>;
  connections: Array<{ id: string; name: string; connectorType: string; lastStatus?: string | null }>;
}> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/federation/sources`);
}

export async function compileFederatedJoin(payload: FederatedJoinCompileRequest): Promise<any> {
  return requestJson("/api/v1/federation/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function listFeatureViews(projectId: string): Promise<{
  health: { backend: string; connected: boolean; memory_entities: number };
  featureViews: OnlineFeatureViewRecord[];
}> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/feature-views`);
}

export async function createFeatureView(
  projectId: string,
  payload: {
    name: string;
    dataset_id: string;
    entity_key: string;
    feature_columns?: string[];
    ttl_seconds?: number;
    max_rows?: number;
  }
): Promise<{ featureView: OnlineFeatureViewRecord; sync: any }> {
  return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}/feature-views`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function syncFeatureView(viewId: string): Promise<{ featureView: OnlineFeatureViewRecord; sync: any }> {
  return requestJson(`/api/v1/feature-views/${encodeURIComponent(viewId)}/sync`, {
    method: "POST",
  });
}

export async function lookupEntityFeatures(
  viewId: string,
  entityId: string
): Promise<{
  featureViewId: string;
  entityKey: string;
  entityId: string;
  features: Record<string, any> | null;
  cache_hit: boolean;
  lookup_latency_ms: number;
  backend: string;
}> {
  return requestJson(
    `/api/v1/feature-views/${encodeURIComponent(viewId)}/entities/${encodeURIComponent(entityId)}`
  );
}

export async function deleteFeatureView(viewId: string): Promise<{ deleted: boolean; id: string; purgedKeys: number }> {
  return requestJson(`/api/v1/feature-views/${encodeURIComponent(viewId)}`, {
    method: "DELETE",
  });
}

export async function bindDeploymentFeatureView(
  deploymentId: string,
  payload: { feature_view_id?: string | null; entity_key_column?: string | null }
): Promise<{ deployment_id: string; feature_view_id?: string | null; entity_key_column?: string | null }> {
  return requestJson(`/api/v1/deployments/${encodeURIComponent(deploymentId)}/feature-view`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
