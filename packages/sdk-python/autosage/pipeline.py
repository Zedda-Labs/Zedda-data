"""
ZenML-style @step and @pipeline decorators for AutoSage Python SDK.
Provides deterministic SHA-256 content-addressable step caching, automatic
step-to-step dependency tracking, and persistence to AutoSage lineage DAGs.
"""

from __future__ import annotations

import contextvars
import hashlib
import inspect
import json
import logging
import platform
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


logger = logging.getLogger("autosage.pipeline")


_ACTIVE_PIPELINE: contextvars.ContextVar[Optional["_PipelineContext"]] = contextvars.ContextVar(
    "_autosage_active_pipeline", default=None
)

# Thread-safe bounded per-project in-process artifact cache: (scope_key, cache_key) -> value
_STEP_ARTIFACT_CACHE: "OrderedDict[Tuple[str, str], Any]" = OrderedDict()
_STEP_CACHE_LOCK = threading.Lock()
_MAX_CACHE_ENTRIES = 512
_TRIVIAL_SCALARS = frozenset({-1, 0, 1, 2, 0.0, 1.0, ""})


def _canonicalize_for_hash(value: Any, depth: int = 0) -> Any:
    """Convert Python values into a deterministic JSON-serializable structure for hashing."""
    if depth > 6:
        return repr(value)[:256]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes_sha256__": hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, (list, tuple)):
        items = [_canonicalize_for_hash(v, depth + 1) for v in value[:200]]
        if len(value) > 200:
            items.append(f"...+{len(value) - 200}")
        return items
    if isinstance(value, dict):
        return {
            str(k): _canonicalize_for_hash(value[k], depth + 1)
            for k in sorted(value.keys(), key=lambda x: str(x))[:200]
        }
    if isinstance(value, set):
        return sorted([_canonicalize_for_hash(v, depth + 1) for v in value], key=lambda x: repr(x))
    # Pandas / Polars DataFrames & NumPy ndarrays — hash full shape, schema/dtype, and data bytes
    if hasattr(value, "hash_rows") and hasattr(value, "schema") and hasattr(value, "shape"):
        try:
            row_hashes = value.hash_rows().to_numpy().tobytes()
            h = hashlib.sha256()
            h.update(repr(getattr(value, "shape", None)).encode("utf-8"))
            h.update(repr(getattr(value, "schema", None)).encode("utf-8"))
            h.update(row_hashes)
            return {"__polars_shape__": str(value.shape), "__hash__": h.hexdigest()}
        except Exception:
            pass
    if hasattr(value, "to_dict") and hasattr(value, "shape") and hasattr(value, "columns") and hasattr(value, "dtypes"):
        try:
            import pandas as pd  # type: ignore

            h = hashlib.sha256()
            h.update(str(getattr(value, "shape", None)).encode("utf-8"))
            h.update(str(list(getattr(value, "columns", []))).encode("utf-8"))
            h.update(str([str(dt) for dt in getattr(value, "dtypes", [])]).encode("utf-8"))
            try:
                row_bytes = pd.util.hash_pandas_object(value, index=True).to_numpy().tobytes()
                h.update(row_bytes)
            except Exception:
                h.update(value.to_csv(index=True).encode("utf-8"))
            return {"__shape__": str(value.shape), "__hash__": h.hexdigest()}
        except Exception:
            pass
    if hasattr(value, "tobytes") and hasattr(value, "shape") and hasattr(value, "dtype"):
        try:
            import numpy as np  # type: ignore

            h = hashlib.sha256()
            h.update(str(getattr(value, "shape", None)).encode("utf-8"))
            h.update(str(getattr(value, "dtype", None)).encode("utf-8"))
            if getattr(value.dtype, "kind", None) == "O":
                h.update(json.dumps(_canonicalize_for_hash(value.tolist(), depth + 1), sort_keys=True).encode("utf-8"))
            else:
                h.update(np.ascontiguousarray(value).tobytes())
            return {"__ndarray_shape__": str(value.shape), "__hash__": h.hexdigest()}
        except Exception:
            pass
    if hasattr(value, "to_dict") and hasattr(value, "shape"):
        try:
            shape = getattr(value, "shape", None)
            payload_json = json.dumps(_canonicalize_for_hash(value.to_dict(), depth + 1), sort_keys=True)
            return {"__shape__": str(shape), "__hash__": hashlib.sha256(payload_json.encode("utf-8")).hexdigest()}
        except Exception:
            pass
    return {"__type__": type(value).__name__, "__repr__": repr(value)[:256]}


def _summarize_value(value: Any) -> Dict[str, Any]:
    """Create bounded JSON metadata summary for DB storage & Lineage UI inspection."""
    if value is None:
        return {"type": "NoneType"}
    if isinstance(value, (bool, int, float, str)):
        return {"type": type(value).__name__, "value": value if not isinstance(value, str) or len(value) <= 200 else value[:200] + "..."}
    if isinstance(value, dict):
        summary: Dict[str, Any] = {"type": "dict", "keys": [str(k) for k in list(value.keys())[:25]]}
        # Preserve AutoSage lineage anchor IDs verbatim so DAG edges auto-connect
        for anchor in ("dataset_id", "training_run_id", "deployment_id", "model_version_id"):
            if anchor in value and isinstance(value[anchor], str):
                summary[anchor] = value[anchor]
        return summary
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "length": len(value)}
    if hasattr(value, "shape"):
        return {"type": type(value).__name__, "shape": str(getattr(value, "shape", ""))}
    return {"type": type(value).__name__, "repr": repr(value)[:160]}


def _summarize_inputs(arguments: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in arguments.items():
        if k == "dataset_id" and isinstance(v, str):
            out["dataset_id"] = v
        elif isinstance(v, (bool, int, float)) or (isinstance(v, str) and len(v) <= 120):
            out[k] = v
        elif isinstance(v, (list, tuple, dict)):
            out[k] = {"type": type(v).__name__, "size": len(v)}
        else:
            out[k] = type(v).__name__
    return out


def _fn_code_digest(fn: Callable[..., Any]) -> str:
    """Stable hash of function bytecode, constants, and source when available."""
    h = hashlib.sha256()
    code = getattr(fn, "__code__", None)
    if code is not None:
        h.update(code.co_code)
        h.update(repr(code.co_varnames).encode("utf-8"))
        for c in code.co_consts:
            h.update(repr(c).encode("utf-8"))
    try:
        src = inspect.getsource(fn)
        h.update(src.encode("utf-8"))
    except Exception:
        pass
    return h.hexdigest()[:16]


def _get_git_commit() -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=0.5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return None


@dataclass
class _RecordedStep:
    id: str
    step_name: str
    execution_order: int
    status: str
    cache_key: str
    cache_hit: bool
    duration_ms: float
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]
    upstream_step_ids: List[str] = field(default_factory=list)
    error_message: Optional[str] = None


class _PipelineContext:
    def __init__(self, pipeline_name: str, cache_enabled: bool, project_id: Optional[str], top_arg_ids: set[int]):
        self.pipeline_name = pipeline_name
        self.cache_enabled = cache_enabled
        self.scope_key = project_id or "local"
        self.top_arg_ids = top_arg_ids
        self.steps: List[_RecordedStep] = []
        self._step_cache_key_by_id: Dict[str, str] = {}
        # Track step outputs to infer upstream dependencies automatically
        self._produced_by_obj_id: Dict[int, str] = {}
        self._produced_values: List[Tuple[str, Any]] = []  # (step_id, output)

    def resolve_upstream(self, bound_args: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        upstream_ids: List[str] = []
        seen = set()

        def _check_val(val: Any) -> None:
            if val is None:
                return
            oid = id(val)
            # 1. Exact object identity for non-interned values returned by prior steps
            if oid in self._produced_by_obj_id and oid not in self.top_arg_ids:
                sid = self._produced_by_obj_id[oid]
                if sid not in seen:
                    seen.add(sid)
                    upstream_ids.append(sid)
                return
            # 2. Scalar fallback ONLY for explicitly passed, non-trivial scalars equal to a prior step's output
            if (
                oid not in self.top_arg_ids
                and isinstance(val, (int, float, str, bytes))
                and not isinstance(val, bool)
                and val not in _TRIVIAL_SCALARS
                and not (isinstance(val, (str, bytes)) and len(val) <= 3)
            ):
                for prev_sid, prev_out in reversed(self._produced_values):
                    if type(prev_out) is type(val) and prev_out == val:
                        if prev_sid not in seen:
                            seen.add(prev_sid)
                            upstream_ids.append(prev_sid)
                        break

        for v in bound_args.values():
            _check_val(v)
            if isinstance(v, (list, tuple)):
                for item in v[:50]:
                    _check_val(item)
            elif isinstance(v, dict):
                for item in list(v.values())[:50]:
                    _check_val(item)

        upstream_keys = [self._step_cache_key_by_id[sid] for sid in upstream_ids if sid in self._step_cache_key_by_id]
        return upstream_ids, upstream_keys

    def record_output(self, step_id: str, cache_key: str, output: Any) -> None:
        self._step_cache_key_by_id[step_id] = cache_key
        if output is not None:
            if not isinstance(output, (int, bool, str, bytes)):
                self._produced_by_obj_id[id(output)] = step_id
            self._produced_values.append((step_id, output))


class StepWrapper:
    """Callable wrapper produced by `@step`."""

    def __init__(self, fn: Callable[..., Any], *, name: Optional[str] = None, cache: bool = True):
        self.fn = fn
        self.step_name = name or fn.__name__
        self.cache_enabled = cache
        self.code_digest = _fn_code_digest(fn)
        self.sig = inspect.signature(fn)
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        ctx = _ACTIVE_PIPELINE.get()
        if ctx is None:
            return self.fn(*args, **kwargs)

        bound = self.sig.bind(*args, **kwargs)
        explicit_args = dict(bound.arguments)
        bound.apply_defaults()
        arguments = dict(bound.arguments)

        upstream_ids, upstream_keys = ctx.resolve_upstream(explicit_args)
        key_payload = {
            "step": self.step_name,
            "code": self.code_digest,
            "args": _canonicalize_for_hash(arguments),
            "upstream": upstream_keys,
        }
        cache_key = hashlib.sha256(
            json.dumps(key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        step_id = str(uuid.uuid4())
        order = len(ctx.steps)
        use_cache = ctx.cache_enabled and self.cache_enabled
        full_cache_key = (ctx.scope_key, cache_key)

        if use_cache:
            with _STEP_CACHE_LOCK:
                if full_cache_key in _STEP_ARTIFACT_CACHE:
                    result = _STEP_ARTIFACT_CACHE[full_cache_key]
                    _STEP_ARTIFACT_CACHE.move_to_end(full_cache_key)
                else:
                    result = inspect.Parameter.empty
            if result is not inspect.Parameter.empty:
                ctx.record_output(step_id, cache_key, result)
                ctx.steps.append(
                    _RecordedStep(
                        id=step_id,
                        step_name=self.step_name,
                        execution_order=order,
                        status="cached",
                        cache_key=cache_key,
                        cache_hit=True,
                        duration_ms=0.0,
                        inputs=_summarize_inputs(arguments),
                        outputs=_summarize_value(result),
                        upstream_step_ids=upstream_ids,
                    )
                )
                return result

        t0 = time.perf_counter()
        try:
            result = self.fn(*args, **kwargs)
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ctx.steps.append(
                _RecordedStep(
                    id=step_id,
                    step_name=self.step_name,
                    execution_order=order,
                    status="failed",
                    cache_key=cache_key,
                    cache_hit=False,
                    duration_ms=duration_ms,
                    inputs=_summarize_inputs(arguments),
                    outputs={},
                    upstream_step_ids=upstream_ids,
                    error_message=str(exc),
                )
            )
            raise

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if use_cache:
            with _STEP_CACHE_LOCK:
                if full_cache_key in _STEP_ARTIFACT_CACHE:
                    _STEP_ARTIFACT_CACHE.move_to_end(full_cache_key)
                elif len(_STEP_ARTIFACT_CACHE) >= _MAX_CACHE_ENTRIES:
                    _STEP_ARTIFACT_CACHE.popitem(last=False)
                _STEP_ARTIFACT_CACHE[full_cache_key] = result

        ctx.record_output(step_id, cache_key, result)
        ctx.steps.append(
            _RecordedStep(
                id=step_id,
                step_name=self.step_name,
                execution_order=order,
                status="completed",
                cache_key=cache_key,
                cache_hit=False,
                duration_ms=duration_ms,
                inputs=_summarize_inputs(arguments),
                outputs=_summarize_value(result),
                upstream_step_ids=upstream_ids,
            )
        )
        return result


class PipelineWrapper:
    """Callable wrapper produced by `@pipeline`."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: Optional[str] = None,
        cache: bool = True,
        client: Any = None,
        project_id: Optional[str] = None,
    ):
        self.fn = fn
        self.pipeline_name = name or fn.__name__
        self.cache_enabled = cache
        self._client = client
        self._project_id = project_id
        self.sig = inspect.signature(fn)
        self.last_run: Optional[Dict[str, Any]] = None
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    def with_options(
        self,
        *,
        client: Any = None,
        project_id: Optional[str] = None,
        use_cache: Optional[bool] = None,
        name: Optional[str] = None,
    ) -> "PipelineWrapper":
        return PipelineWrapper(
            self.fn,
            name=name or self.pipeline_name,
            cache=self.cache_enabled if use_cache is None else use_cache,
            client=client if client is not None else self._client,
            project_id=project_id if project_id is not None else self._project_id,
        )

    def _execute(self, *args: Any, **kwargs: Any) -> Tuple[Any, Dict[str, Any]]:
        bound = self.sig.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        top_arg_ids = {id(v) for v in arguments.values() if v is not None}

        pid = self._project_id or (getattr(self._client, "project_id", None) if self._client is not None else None)
        ctx = _PipelineContext(
            pipeline_name=self.pipeline_name,
            cache_enabled=self.cache_enabled,
            project_id=pid,
            top_arg_ids=top_arg_ids,
        )
        token = _ACTIVE_PIPELINE.set(ctx)
        t0 = time.perf_counter()
        status = "completed"
        err: Optional[Exception] = None
        result: Any = None
        try:
            result = self.fn(*args, **kwargs)
        except Exception as exc:
            status = "failed"
            err = exc
        finally:
            _ACTIVE_PIPELINE.reset(token)

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        run_payload = {
            "project_id": pid or "",
            "name": self.pipeline_name,
            "status": status,
            "cache_enabled": self.cache_enabled,
            "duration_ms": duration_ms,
            "git_commit": _get_git_commit(),
            "params": _summarize_inputs(arguments),
            "env_snapshot": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
            "steps": [
                {
                    "id": s.id,
                    "step_name": s.step_name,
                    "execution_order": s.execution_order,
                    "status": s.status,
                    "cache_key": s.cache_key,
                    "cache_hit": s.cache_hit,
                    "duration_ms": s.duration_ms,
                    "inputs": s.inputs,
                    "outputs": s.outputs,
                    "upstream_step_ids": s.upstream_step_ids,
                    "error_message": s.error_message,
                }
                for s in ctx.steps
            ],
        }

        persisted_run: Dict[str, Any] = {**run_payload, "persisted": False}
        if self._client is not None and pid:
            try:
                persisted_run = self._client._request("POST", "/api/v1/sdk/pipelines", json=run_payload)
                if isinstance(persisted_run, dict):
                    persisted_run.setdefault("persisted", True)
            except Exception as persist_exc:
                logger.warning("Failed to persist pipeline run '%s': %s", self.pipeline_name, persist_exc)
                if err is None:
                    raise
        else:
            logger.warning(
                "Pipeline '%s' executed locally without server persistence (client or project_id not configured).",
                self.pipeline_name,
            )
        self.last_run = persisted_run

        if err is not None:
            raise err
        return result, persisted_run

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        result, _ = self._execute(*args, **kwargs)
        return result


def step(fn: Optional[Callable[..., Any]] = None, *, cache: bool = True, name: Optional[str] = None):
    """Decorator marking a Python function as a cacheable AutoSage DAG step."""
    def _wrap(target: Callable[..., Any]) -> StepWrapper:
        return StepWrapper(target, name=name, cache=cache)

    if fn is not None and callable(fn):
        return _wrap(fn)
    return _wrap


def pipeline(fn: Optional[Callable[..., Any]] = None, *, name: Optional[str] = None, cache: bool = True):
    """Decorator marking a Python function as an executable AutoSage DAG pipeline."""
    def _wrap(target: Callable[..., Any]) -> PipelineWrapper:
        return PipelineWrapper(target, name=name, cache=cache)

    if fn is not None and callable(fn):
        return _wrap(fn)
    return _wrap
