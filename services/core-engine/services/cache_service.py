"""
AutoSage Core Engine — ZenML-Style Step Content-Hash Caching & ClearML Env Telemetry Service
"""

import hashlib
import json
import os
import platform
import socket
import sys
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from models.orm_models import Dataset, StepExecutionCache, utc_now


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def compute_step_cache_key(
    project_id: str,
    step_type: str,
    input_fingerprint: str,
    params: Dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 content-addressable cache key for a pipeline step."""
    payload = f"{project_id}|{step_type}|{input_fingerprint}|{canonical_json(params)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dataset_fingerprint(dataset: Dataset) -> str:
    """Generate an immutable fingerprint for a Dataset snapshot."""
    return (
        f"{dataset.id}:{dataset.storage_key or ''}:{dataset.row_count}:"
        f"{dataset.col_count}:{dataset.file_size_bytes}"
    )


async def get_cache_entry(db: AsyncSession, cache_key: str) -> Optional[StepExecutionCache]:
    return await db.get(StepExecutionCache, cache_key)


async def upsert_cache_entry(
    db: AsyncSession,
    cache_key: str,
    project_id: str,
    step_type: str,
    output_entity_id: str,
    duration_ms: float,
    output_payload: Optional[Dict[str, Any]] = None,
) -> StepExecutionCache:
    existing = await db.get(StepExecutionCache, cache_key)
    if existing:
        existing.output_entity_id = output_entity_id
        existing.duration_ms = round(float(duration_ms), 2)
        existing.output_payload_json = output_payload or {}
        existing.created_at = utc_now()
        return existing

    entry = StepExecutionCache(
        cache_key=cache_key,
        project_id=project_id,
        step_type=step_type,
        output_entity_id=output_entity_id,
        output_payload_json=output_payload or {},
        duration_ms=round(float(duration_ms), 2),
        created_at=utc_now(),
    )
    db.add(entry)
    return entry


async def invalidate_cache_entry(db: AsyncSession, cache_key: str) -> None:
    existing = await db.get(StepExecutionCache, cache_key)
    if existing:
        await db.delete(existing)


def collect_env_snapshot(extra_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Capture ClearML-style execution environment & package telemetry cleanly."""
    import sklearn

    snap: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(terse=True),
        "cpuCount": os.cpu_count() or 1,
        "sklearn": getattr(sklearn, "__version__", "unknown"),
    }
    try:
        import lightgbm
        snap["lightgbm"] = getattr(lightgbm, "__version__", "unknown")
    except Exception:
        pass
    try:
        import xgboost
        snap["xgboost"] = getattr(xgboost, "__version__", "unknown")
    except Exception:
        pass
    try:
        import torch
        snap["torch"] = getattr(torch, "__version__", "unknown")
    except Exception:
        pass
    if extra_params:
        snap["runConfig"] = extra_params
    return snap


def is_mlflow_reachable(timeout_s: float = 0.2) -> bool:
    """Quickly check whether MLFLOW_TRACKING_URI is file-backed or listening on TCP."""
    uri = (settings.MLFLOW_TRACKING_URI or "").strip()
    if not uri:
        return False
    if uri.startswith("file:") or uri.startswith("sqlite:") or "://" not in uri:
        return True
    try:
        parsed = urlparse(uri)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except Exception:
        return False
