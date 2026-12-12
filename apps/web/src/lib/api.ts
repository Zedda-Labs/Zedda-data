import type {
  BatchPredictionResponse,
  DatasetProfile,
  ExplainabilityResult,
  PipelineRunRecord,
  ProjectLineage,
} from "./types";

const API_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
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
    const res = await fetch(`${API_BASE}/health`, { signal: controller.signal });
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

export async function profileDataset(datasetId: string): Promise<DatasetProfile> {
  return requestJson<DatasetProfile>(`/api/v1/datasets/${encodeURIComponent(datasetId)}/profile`, {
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

export async function getAutoCleanSteps(
  datasetId: string
): Promise<{ steps: Array<{ type: string; column?: string; params?: Record<string, any>; reason?: string }>; count: number }> {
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
  features: Record<string, any>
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
}> {
  return requestJson(`/api/v1/predict/${encodeURIComponent(deploymentId)}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({ features }),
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
  const res = await fetch(`${API_BASE}/api/v1/export/projects/${encodeURIComponent(projectId)}/python`);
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

export async function createSampleVisionDataset(projectId: string, samplesPerClass = 16): Promise<any> {
  return requestJson(`/api/v1/vision/${encodeURIComponent(projectId)}/datasets/sample?samples_per_class=${samplesPerClass}`, {
    method: "POST",
  });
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
