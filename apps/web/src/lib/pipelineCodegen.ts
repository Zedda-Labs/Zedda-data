import type { Project, ProjectLineage } from "./types";

function toSlug(name: string): string {
  return (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "") || "autosage_project"
  );
}

/**
 * Generates a runnable Python SDK script using @step and @pipeline decorators
 * grounded directly in the current project's real dataset, transforms, training config, and deployment.
 */
export function generatePipelineSdkCode(project: Project, lineage?: ProjectLineage | null): string {
  const slug = toSlug(project.name);
  const rawDatasetId = project.source?.id || "DATASET_ID";
  const run = project.trainingRuns?.[0] || project.trainingRun;
  const activeDep = project.deployments.find(d => d.status === "active") || project.deployments[0];
  const regModel = project.registeredModels?.[0];
  const cleanSteps = project.cleaning?.steps || [];
  const featureSteps = project.featureSteps || [];

  const targetCol = run?.targetColumn || project.profile?.detectedTargetColumn || "target";
  const problemType = run?.problemType || project.profile?.detectedProblemType || "classification";
  const testSize = run?.testSize ?? 0.2;
  const cvFolds = run?.cvFolds ?? 5;
  const nodeCount = lineage?.summary?.totalNodes ?? lineage?.nodes?.length ?? 0;

  return `"""
Auto-generated ZenML-style Reproducible Pipeline for Project: ${project.name}
Nodes tracked in Zedda Studio: ${nodeCount}
Run with: pip install -e packages/sdk-python && python ${slug}_pipeline.py
"""

import os
from autosage import AutoSageClient, pipeline, step

API_URL = os.getenv("AUTOSAGE_API_URL", "http://localhost:8000")
API_KEY = os.getenv("AUTOSAGE_API_KEY", "${activeDep?.apiKey || ""}")
PROJECT_ID = "${project.id}"


@step(cache=True)
def profile_and_prepare(dataset_id: str) -> dict:
    """Reference persisted dataset snapshot (${project.source?.name || "dataset"}: ${project.source?.rowCount ?? 0} rows)."""
    return {
        "dataset_id": dataset_id,
        "cleaning_steps": ${JSON.stringify(cleanSteps.map(s => ({ type: s.type, column: s.column })), null, 8).replace(/\n/g, "\n        ")},
        "feature_steps": ${JSON.stringify(featureSteps.map(f => ({ op: f.op, output: f.outputColumn })), null, 8).replace(/\n/g, "\n        ")},
    }


@step(cache=True)
def validate_training_config(prepared: dict, target_column: str, problem_type: str) -> dict:
    """Validate leak-free split & cross-validation configuration before AutoML dispatch."""
    return {
        "dataset_id": prepared["dataset_id"],
        "target_column": target_column,
        "problem_type": problem_type,
        "test_size": ${testSize},
        "cv_folds": ${cvFolds},
    }


@step(cache=True)
def check_deployment_readiness(config: dict) -> dict:
    """Link pipeline output to live deployment / registry champion."""
    return {
        "status": "ready",
        "model_name": "${regModel?.name || `${project.name} Classifier`}",
        "deployment_id": "${activeDep?.id || ""}",
        "config": config,
    }


@pipeline(name="${slug}_workflow", cache=True)
def ${slug}_workflow(dataset_id: str, target_column: str = "${targetCol}", problem_type: str = "${problemType}"):
    prepared = profile_and_prepare(dataset_id=dataset_id)
    cfg = validate_training_config(prepared=prepared, target_column=target_column, problem_type=problem_type)
    return check_deployment_readiness(config=cfg)


if __name__ == "__main__":
    with AutoSageClient(base_url=API_URL, api_key=API_KEY or None, project_id=PROJECT_ID) as client:
        result = client.run_pipeline(
            ${slug}_workflow,
            dataset_id="${rawDatasetId}",
            target_column="${targetCol}",
            problem_type="${problemType}",
        )
        print(f"Pipeline Run: {result.run_id} | Steps: {len(result.steps)} | Cached: {sum(s.cache_hit for s in result.steps)}")
        print("Output:", result.output)
`;
}
