"""
Project Lineage DAG Builder Service (ZenML-style Artifact & Execution Graph).
Constructs deterministic nodes, validated edges, and a chronological execution timeline
from real persisted database entities (no synthetic or inferred missing links).
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.orm_models import (
    Dataset,
    TrainingRun,
    ModelArtifact,
    RegisteredModel,
    ModelVersion,
    Deployment,
    DriftReport,
    PipelineRun,
    PipelineStepRun,
)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt else None


def serialize_pipeline_run(pr: PipelineRun, steps: List[PipelineStepRun]) -> Dict[str, Any]:
    """Serialize a PipelineRun and its ordered PipelineStepRun children cleanly."""
    ordered = sorted(steps, key=lambda s: (s.execution_order or 0, s.created_at or datetime.min))
    return {
        "id": pr.id,
        "project_id": pr.project_id,
        "name": pr.name,
        "status": pr.status,
        "cache_enabled": bool(pr.cache_enabled),
        "duration_ms": round(pr.duration_ms or 0.0, 2),
        "git_commit": pr.git_commit,
        "params": pr.params_json or {},
        "env_snapshot": pr.env_snapshot_json or {},
        "created_at": _iso(pr.created_at),
        "completed_at": _iso(pr.completed_at),
        "steps": [
            {
                "id": s.id,
                "pipeline_run_id": s.pipeline_run_id,
                "step_name": s.step_name,
                "execution_order": s.execution_order or 0,
                "status": s.status,
                "cache_key": s.cache_key,
                "cache_hit": bool(s.cache_hit),
                "duration_ms": round(s.duration_ms or 0.0, 2),
                "inputs": s.inputs_json or {},
                "outputs": s.outputs_json or {},
                "upstream_step_ids": s.upstream_step_ids_json or [],
                "error_message": s.error_message,
                "created_at": _iso(s.created_at),
            }
            for s in ordered
        ],
    }


async def build_project_lineage(db: AsyncSession, project_id: str) -> Dict[str, Any]:
    """Build complete validated lineage DAG + timeline for a project."""
    datasets = (
        await db.execute(
            select(Dataset).where(Dataset.project_id == project_id).order_by(Dataset.created_at.asc())
        )
    ).scalars().all()

    training_runs = (
        await db.execute(
            select(TrainingRun).where(TrainingRun.project_id == project_id).order_by(TrainingRun.started_at.asc())
        )
    ).scalars().all()

    run_ids = [tr.id for tr in training_runs]
    artifacts: List[ModelArtifact] = []
    if run_ids:
        artifacts = (
            await db.execute(
                select(ModelArtifact).where(ModelArtifact.training_run_id.in_(run_ids))
            )
        ).scalars().all()

    reg_models = (
        await db.execute(
            select(RegisteredModel).where(RegisteredModel.project_id == project_id)
        )
    ).scalars().all()
    reg_name_by_id = {rm.id: rm.name for rm in reg_models}

    model_versions = (
        await db.execute(
            select(ModelVersion).where(ModelVersion.project_id == project_id).order_by(ModelVersion.created_at.asc())
        )
    ).scalars().all()

    deployments = (
        await db.execute(
            select(Deployment).where(Deployment.project_id == project_id).order_by(Deployment.created_at.asc())
        )
    ).scalars().all()

    dep_ids = [d.id for d in deployments]
    drift_reports: List[DriftReport] = []
    if dep_ids:
        drift_reports = (
            await db.execute(
                select(DriftReport).where(DriftReport.deployment_id.in_(dep_ids)).order_by(DriftReport.created_at.asc())
            )
        ).scalars().all()

    pipeline_runs = (
        await db.execute(
            select(PipelineRun).where(PipelineRun.project_id == project_id).order_by(PipelineRun.created_at.asc())
        )
    ).scalars().all()

    pipeline_steps = (
        await db.execute(
            select(PipelineStepRun)
            .where(PipelineStepRun.project_id == project_id)
            .order_by(PipelineStepRun.execution_order.asc(), PipelineStepRun.created_at.asc())
        )
    ).scalars().all()

    nodes: List[Dict[str, Any]] = []
    raw_edges: List[Tuple[str, str, str]] = []
    timeline: List[Dict[str, Any]] = []

    def add_node(
        node_id: str,
        entity_id: str,
        kind: str,
        node_type: str,
        label: str,
        status: str,
        metrics: Dict[str, Any],
        created_at: Optional[datetime],
    ) -> None:
        nodes.append(
            {
                "id": node_id,
                "entityId": entity_id,
                "kind": kind,
                "nodeType": node_type,
                "label": label,
                "status": status,
                "metrics": metrics,
                "createdAt": _iso(created_at),
            }
        )

    # 1. Datasets (canonical: raw, clean, features, joined, vision + legacy aliases cleaned/engineered)
    from services import data_service

    for d in datasets:
        stage = data_service.normalize_dataset_stage(d.stage)
        node_type = {
            data_service.DATASET_STAGE_RAW: "dataset_raw",
            data_service.DATASET_STAGE_CLEAN: "dataset_clean",
            data_service.DATASET_STAGE_FEATURES: "dataset_features",
            data_service.DATASET_STAGE_JOINED: "dataset_joined",
        }.get(stage, f"dataset_{stage}")

        add_node(
            node_id=f"dataset:{d.id}",
            entity_id=d.id,
            kind="dataset",
            node_type=node_type,
            label=d.name,
            status="completed",
            metrics={
                "stage": stage,
                "modality": d.modality or "tabular",
                "rows": d.row_count or 0,
                "columns": d.col_count or 0,
                "durationMs": round(d.duration_ms or 0.0, 2),
                "cacheKey": d.cache_key,
            },
            created_at=d.created_at,
        )
        timeline.append(
            {
                "id": d.id,
                "kind": "dataset",
                "label": f"{d.name} ({stage})",
                "status": "completed",
                "durationMs": round(d.duration_ms or 0.0, 2),
                "cacheHit": False,
                "createdAt": _iso(d.created_at),
            }
        )
        if d.parent_dataset_id:
            edge_label = (
                "features" if stage == data_service.DATASET_STAGE_FEATURES
                else ("clean" if stage == data_service.DATASET_STAGE_CLEAN else stage)
            )
            raw_edges.append((f"dataset:{d.parent_dataset_id}", f"dataset:{d.id}", edge_label))

        meta = d.metadata_json or {}
        join_meta = meta.get("join") if isinstance(meta, dict) else None
        if isinstance(join_meta, dict):
            for key_name in ("leftDatasetId", "rightDatasetId"):
                parent_id = join_meta.get(key_name)
                if parent_id:
                    raw_edges.append((f"dataset:{parent_id}", f"dataset:{d.id}", "join"))

    # 2. Training Runs & Model Artifacts
    for tr in training_runs:
        is_sdk_run = tr.dataset_id is None or ((tr.params_json or {}).get("framework") == "custom")
        target_suffix = f" [{tr.target_column}]" if tr.target_column else ""
        add_node(
            node_id=f"train:{tr.id}",
            entity_id=tr.id,
            kind="training_run",
            node_type="training_sdk" if is_sdk_run else "training_run",
            label=f"Train {tr.problem_type}{target_suffix}",
            status="cached" if tr.cache_hit else tr.status,
            metrics={
                "problemType": tr.problem_type,
                "target": tr.target_column,
                "durationMs": round(tr.duration_ms or 0.0, 2),
                "cacheHit": bool(tr.cache_hit),
                "cacheKey": tr.cache_key,
                "mlflowRunId": tr.mlflow_run_id,
            },
            created_at=tr.started_at,
        )
        timeline.append(
            {
                "id": tr.id,
                "kind": "training_run",
                "label": f"Training ({tr.problem_type}{target_suffix})",
                "status": "cached" if tr.cache_hit else tr.status,
                "durationMs": round(tr.duration_ms or 0.0, 2),
                "cacheHit": bool(tr.cache_hit),
                "createdAt": _iso(tr.started_at),
            }
        )
        if tr.dataset_id:
            raw_edges.append((f"dataset:{tr.dataset_id}", f"train:{tr.id}", "trains_on"))

    run_started_by_id = {tr.id: tr.started_at for tr in training_runs}
    for art in artifacts:
        add_node(
            node_id=f"model:{art.id}",
            entity_id=art.id,
            kind="model_artifact",
            node_type="model_best" if art.is_best else "model_artifact",
            label=art.algorithm or art.name,
            status=art.status or "trained",
            metrics={
                "name": art.name,
                "framework": art.framework,
                "testScore": round(art.test_score or 0.0, 4),
                "cvScore": round(art.cv_score or 0.0, 4),
                "trainScore": round(art.train_score or 0.0, 4),
                "fitTimeMs": round(art.fit_time_ms or 0.0, 2),
                "isBest": bool(art.is_best),
                "isOverfit": bool(art.is_overfit),
            },
            created_at=run_started_by_id.get(art.training_run_id),
        )
        raw_edges.append(
            (
                f"train:{art.training_run_id}",
                f"model:{art.id}",
                "produces_best" if art.is_best else "produces",
            )
        )

    # 3. Registry Versions
    version_by_dep_id: Dict[str, str] = {}
    for mv in model_versions:
        reg_name = reg_name_by_id.get(mv.registered_model_id, "Model")
        add_node(
            node_id=f"version:{mv.id}",
            entity_id=mv.id,
            kind="model_version",
            node_type="registry_version",
            label=f"{reg_name} v{mv.version} ({mv.stage})",
            status=mv.stage,
            metrics={
                "registeredModel": reg_name,
                "registeredModelId": mv.registered_model_id,
                "version": mv.version,
                "stage": mv.stage,
                "algorithm": mv.algorithm,
                "framework": mv.framework,
                "isApproved": bool(mv.is_approved),
                "metrics": mv.metrics_json or {},
            },
            created_at=mv.created_at,
        )
        timeline.append(
            {
                "id": mv.id,
                "kind": "model_version",
                "label": f"Registered {reg_name} v{mv.version} ({mv.stage})",
                "status": mv.stage,
                "durationMs": 0.0,
                "cacheHit": False,
                "createdAt": _iso(mv.created_at),
            }
        )
        if mv.deployment_id:
            version_by_dep_id[mv.deployment_id] = mv.id
        if mv.model_artifact_id:
            raw_edges.append((f"model:{mv.model_artifact_id}", f"version:{mv.id}", "registered_as"))
        elif mv.training_run_id:
            raw_edges.append((f"train:{mv.training_run_id}", f"version:{mv.id}", "registered_as"))

    # 4. Deployments & Drift Reports
    for dep in deployments:
        add_node(
            node_id=f"deploy:{dep.id}",
            entity_id=dep.id,
            kind="deployment",
            node_type="deployment",
            label=f"Endpoint {dep.version} ({dep.stage})",
            status=dep.status,
            metrics={
                "version": dep.version,
                "stage": dep.stage,
                "status": dep.status,
                "totalPredictions": dep.total_predictions or 0,
                "avgLatencyMs": round(dep.avg_latency_ms or 0.0, 2),
                "endpointPath": dep.endpoint_path,
            },
            created_at=dep.created_at,
        )
        timeline.append(
            {
                "id": dep.id,
                "kind": "deployment",
                "label": f"Deployed {dep.version} ({dep.stage})",
                "status": dep.status,
                "durationMs": round(dep.avg_latency_ms or 0.0, 2),
                "cacheHit": False,
                "createdAt": _iso(dep.created_at),
            }
        )
        linked_mv = dep.model_version_id or version_by_dep_id.get(dep.id)
        if linked_mv:
            raw_edges.append((f"version:{linked_mv}", f"deploy:{dep.id}", "deployed_to"))
        elif dep.model_artifact_id:
            raw_edges.append((f"model:{dep.model_artifact_id}", f"deploy:{dep.id}", "deployed_to"))

    for dr in drift_reports:
        add_node(
            node_id=f"drift:{dr.id}",
            entity_id=dr.id,
            kind="drift_report",
            node_type="drift_report",
            label=f"Drift PSI {round(dr.overall_drift_score or 0.0, 3)} ({dr.drift_level})",
            status=dr.drift_level,
            metrics={
                "overallDriftScore": round(dr.overall_drift_score or 0.0, 4),
                "driftLevel": dr.drift_level,
            },
            created_at=dr.created_at,
        )
        raw_edges.append((f"deploy:{dr.deployment_id}", f"drift:{dr.id}", "monitored_by"))

    # 5. ZenML-style SDK Pipelines & Steps
    pr_by_id = {pr.id: pr for pr in pipeline_runs}
    pipeline_step_ids: Set[str] = {sr.id for sr in pipeline_steps}
    step_name_to_id_by_run: Dict[str, Dict[str, str]] = {}
    for sr in pipeline_steps:
        step_name_to_id_by_run.setdefault(sr.pipeline_run_id, {})[sr.step_name] = sr.id

    for pr in pipeline_runs:
        timeline.append(
            {
                "id": pr.id,
                "kind": "pipeline_run",
                "label": f"Pipeline {pr.name}",
                "status": pr.status,
                "durationMs": round(pr.duration_ms or 0.0, 2),
                "cacheHit": False,
                "createdAt": _iso(pr.created_at),
            }
        )

    for sr in pipeline_steps:
        pr = pr_by_id.get(sr.pipeline_run_id)
        pr_name = pr.name if pr else "pipeline"
        add_node(
            node_id=f"pipe_step:{sr.id}",
            entity_id=sr.id,
            kind="pipeline_step",
            node_type="pipeline_step_cached" if sr.cache_hit else "pipeline_step",
            label=f"{pr_name}.{sr.step_name}",
            status="cached" if sr.cache_hit else sr.status,
            metrics={
                "pipelineRunId": sr.pipeline_run_id,
                "pipelineName": pr_name,
                "stepName": sr.step_name,
                "order": sr.execution_order or 0,
                "cacheHit": bool(sr.cache_hit),
                "cacheKey": sr.cache_key,
                "durationMs": round(sr.duration_ms or 0.0, 2),
                "outputs": sr.outputs_json or {},
            },
            created_at=sr.created_at,
        )
        run_step_lookup = step_name_to_id_by_run.get(sr.pipeline_run_id, {})
        for up in (sr.upstream_step_ids_json or []):
            resolved_up = up if up in pipeline_step_ids else run_step_lookup.get(up)
            if resolved_up and resolved_up != sr.id:
                raw_edges.append((f"pipe_step:{resolved_up}", f"pipe_step:{sr.id}", "depends_on"))

        # Optional cross-links when SDK steps consume/emit platform entities
        ins = sr.inputs_json or {}
        outs = sr.outputs_json or {}
        if isinstance(ins, dict) and ins.get("dataset_id"):
            raw_edges.append((f"dataset:{ins['dataset_id']}", f"pipe_step:{sr.id}", "consumes"))
        if isinstance(outs, dict):
            if outs.get("dataset_id"):
                raw_edges.append((f"pipe_step:{sr.id}", f"dataset:{outs['dataset_id']}", "produces"))
            if outs.get("training_run_id"):
                raw_edges.append((f"pipe_step:{sr.id}", f"train:{outs['training_run_id']}", "triggers"))
            if outs.get("deployment_id"):
                raw_edges.append((f"pipe_step:{sr.id}", f"deploy:{outs['deployment_id']}", "deploys"))

    # Keep ONLY validated, deduplicated edges whose endpoints both exist in nodes
    node_ids: Set[str] = {n["id"] for n in nodes}
    seen_edges: Set[Tuple[str, str, str]] = set()
    edges: List[Dict[str, str]] = []
    for src, tgt, lbl in raw_edges:
        if src in node_ids and tgt in node_ids and src != tgt:
            sig = (src, tgt, lbl)
            if sig not in seen_edges:
                seen_edges.add(sig)
                edges.append(
                    {
                        "id": f"edge:{len(edges) + 1}",
                        "source": src,
                        "target": tgt,
                        "label": lbl,
                    }
                )

    timeline.sort(key=lambda item: item.get("createdAt") or "")

    return {
        "project_id": project_id,
        "nodes": nodes,
        "edges": edges,
        "timeline": timeline,
        "summary": {
            "totalNodes": len(nodes),
            "totalEdges": len(edges),
            "datasets": len(datasets),
            "trainingRuns": len(training_runs),
            "modelVersions": len(model_versions),
            "deployments": len(deployments),
            "pipelineRuns": len(pipeline_runs),
        },
    }
