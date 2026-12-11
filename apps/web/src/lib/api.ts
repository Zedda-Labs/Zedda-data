import type { DatasetProfile } from "./types";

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

export async function startTrainingRun(
  projectId: string,
  payload: {
    dataset_id: string;
    target_column: string;
    problem_type: string;
    test_size: number;
    cv_folds: number;
    feature_columns?: string[];
  }
): Promise<any> {
  return requestJson(`/api/v1/training/${encodeURIComponent(projectId)}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export interface DeployModelResponse {
  id: string;
  project_id: string;
  version: string;
  status: string;
  api_key: string;
  endpoint_path: string;
  created_at: string;
  curl_example: string;
}

export async function deployModel(projectId: string, modelArtifactId: string): Promise<DeployModelResponse> {
  return requestJson<DeployModelResponse>(`/api/v1/projects/${encodeURIComponent(projectId)}/deploy`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_artifact_id: modelArtifactId }),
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
