import atexit
import gzip
import io
import json
import logging
import math
import os
import pathlib
import queue
import threading
import time
import warnings
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import httpx

from autosage.exceptions import AutoSageAPIError, GovernanceGateError
from autosage.models import (
    BatchPredictionResult,
    BoundingBox,
    PipelineExecutionResult,
    PredictionResult,
    RegistrySummary,
)
from autosage.pipeline import PipelineWrapper


class SDKRun:
    """Custom experiment run context returned by `client.start_run(...)`."""

    def __init__(self, client: "AutoSageClient", run_id: str, artifact_id: str, project_id: str):
        self.client = client
        self.run_id = run_id
        self.artifact_id = artifact_id
        self.project_id = project_id
        self._params: Dict[str, Any] = {}
        self._metrics: Dict[str, float] = {}
        self._history: List[Dict[str, Any]] = []
        self._closed = False

    def log_params(self, params: Dict[str, Any]) -> "SDKRun":
        self._params.update(params)
        self.client._request("PATCH", f"/api/v1/sdk/runs/{self.run_id}", json={"params": self._params})
        return self

    def log_metrics(self, metrics: Dict[str, float]) -> "SDKRun":
        self._metrics.update({k: float(v) for k, v in metrics.items()})
        self.client._request("PATCH", f"/api/v1/sdk/runs/{self.run_id}", json={"metrics": self._metrics})
        return self

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: Optional[float] = None,
        val_metric: Optional[float] = None,
    ) -> "SDKRun":
        point: Dict[str, Any] = {"epoch": int(epoch), "train_loss": float(train_loss)}
        if val_loss is not None:
            point["val_loss"] = float(val_loss)
        if val_metric is not None:
            point["val_metric"] = float(val_metric)
        self._history.append(point)
        self.client._request(
            "PATCH",
            f"/api/v1/sdk/runs/{self.run_id}",
            json={"training_history": self._history},
        )
        return self

    def log_artifact(
        self,
        artifact: Union[str, pathlib.Path, bytes],
        filename: Optional[str] = None,
        artifact_format: str = "onnx",
    ) -> Dict[str, Any]:
        if isinstance(artifact, (str, pathlib.Path)):
            path = pathlib.Path(artifact)
            raw_bytes = path.read_bytes()
            fname = filename or path.name
        else:
            raw_bytes = bytes(artifact)
            fname = filename or f"model.{artifact_format}"

        return self.client._request(
            "POST",
            f"/api/v1/sdk/runs/{self.run_id}/artifact",
            data={"artifact_format": artifact_format},
            files={"file": (fname, io.BytesIO(raw_bytes), "application/octet-stream")},
        )

    def finish(
        self,
        status: str = "completed",
        register_as: Optional[str] = None,
        stage: str = "draft",
        error_message: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self._closed:
            return {"run_id": self.run_id, "artifact_id": self.artifact_id, "status": status}
        payload: Dict[str, Any] = {
            "status": status,
            "metrics": self._metrics or None,
            "params": self._params or None,
            "training_history": self._history or None,
            "error_message": error_message,
        }
        if register_as:
            payload["register_model_name"] = register_as
            payload["stage"] = stage
        res = self.client._request("PATCH", f"/api/v1/sdk/runs/{self.run_id}", json=payload)
        self._closed = True
        return res

    def __enter__(self) -> "SDKRun":
        return self

    def __exit__(self, exc_type, exc_val, _tb):
        if not self._closed:
            try:
                self.finish(
                    status="failed" if exc_type is not None else "completed",
                    error_message=str(exc_val) if exc_type is not None else None,
                )
            except Exception:
                pass
        return False


class _OpenAICompletionsProxy:
    def __init__(self, client: "AutoSageClient", default_provider: str = "openai"):
        self._client = client
        self._provider = default_provider

    def create(
        self,
        *,
        model: str = "gpt-4o-mini",
        messages: List[Dict[str, str]],
        provider: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        project_id: Optional[str] = None,
        project_tag: Optional[str] = None,
        redact_pii: bool = True,
        block_injections: bool = True,
        simulate_if_unconfigured: bool = False,
    ) -> Dict[str, Any]:
        return self._client.llm_chat(
            messages=messages,
            model=model,
            provider=provider or self._provider,
            temperature=temperature,
            max_tokens=max_tokens,
            project_id=project_id,
            project_tag=project_tag,
            redact_pii=redact_pii,
            block_injections=block_injections,
            simulate_if_unconfigured=simulate_if_unconfigured,
        )


class _OpenAIChatNamespace:
    def __init__(self, client: "AutoSageClient", default_provider: str = "openai"):
        self.completions = _OpenAICompletionsProxy(client, default_provider=default_provider)


class AutoSageOpenAIWrapper:
    """Drop-in OpenAI-style wrapper (`client.chat.completions.create(...)`) routed via AutoSage LLM Gateway."""

    def __init__(self, autosage_client: "AutoSageClient", provider: str = "openai"):
        self.chat = _OpenAIChatNamespace(autosage_client, default_provider=provider)


class UnifiedLLMNamespace:
    """Fluent LLM FinOps helper (`ai.llm.generate(...)`) with automatic project_tag cost attribution."""

    def __init__(self, client: "AutoSageClient"):
        self._client = client

    def generate(
        self,
        prompt: str = "",
        *,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        project_tag: Optional[str] = None,
        project_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        redact_pii: bool = True,
        block_injections: bool = True,
        simulate_if_unconfigured: bool = False,
    ) -> Dict[str, Any]:
        payload_msgs = list(messages or [])
        if not payload_msgs:
            if system_prompt:
                payload_msgs.append({"role": "system", "content": system_prompt})
            payload_msgs.append({"role": "user", "content": prompt})
        return self._client.llm_chat(
            payload_msgs,
            model=model,
            provider=provider,
            temperature=temperature,
            max_tokens=max_tokens,
            project_id=project_id,
            project_tag=project_tag,
            redact_pii=redact_pii,
            block_injections=block_injections,
            simulate_if_unconfigured=simulate_if_unconfigured,
        )


logger = logging.getLogger("autosage.sdk")


class _TelemetryBatcher:
    """Thread-safe non-blocking background daemon queue flushing gzipped inference telemetry in batches."""

    def __init__(
        self,
        client: "AutoSageClient",
        *,
        flush_interval: float = 2.0,
        batch_size: int = 50,
        max_queue_size: int = 10000,
        max_retries: int = 2,
    ):
        self._client_ref = weakref.ref(client)
        self._queue: "queue.Queue[Tuple[str, Dict[str, Any]]]" = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self._flush_interval = max(0.2, float(flush_interval))
        self._batch_size = max(1, min(int(batch_size), 500))
        self._max_retries = max(0, int(max_retries))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._atexit_registered = False
        self.dropped_count: int = 0
        self.failed_flushes: int = 0

    def _ensure_started(self) -> None:
        with self._lock:
            if self._stop_event.is_set():
                return
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run_loop, name="autosage-telemetry", daemon=True)
                self._thread.start()
            if not self._atexit_registered:
                self._atexit_registered = True
                ref = self._client_ref

                def _drain_on_exit() -> None:
                    c = ref()
                    if c is not None:
                        try:
                            c.flush_telemetry()
                        except Exception:
                            pass

                atexit.register(_drain_on_exit)

    def enqueue(self, deployment_id: str, record: Dict[str, Any]) -> bool:
        self._ensure_started()
        try:
            self._queue.put_nowait((deployment_id, record))
            return True
        except queue.Full:
            with self._lock:
                self.dropped_count += 1
            warnings.warn(
                f"AutoSage telemetry queue full (dropped={self.dropped_count}); increase flush frequency.",
                RuntimeWarning,
                stacklevel=2,
            )
            return False

    def _send_chunk_with_retry(self, client: "AutoSageClient", dep_id: str, chunk: List[Dict[str, Any]]) -> bool:
        raw_json = json.dumps({"deployment_id": dep_id, "records": chunk}).encode("utf-8")
        gz = gzip.compress(raw_json)
        for attempt in range(self._max_retries + 1):
            try:
                client._request(
                    "POST",
                    "/api/v1/ingest/telemetry-batch",
                    content=gz,
                    headers={"Content-Encoding": "gzip", "Content-Type": "application/json"},
                )
                return True
            except AutoSageAPIError as exc:
                if exc.status_code < 500:
                    logger.warning("Dropping rejected telemetry batch for %s (HTTP %s)", dep_id, exc.status_code)
                    with self._lock:
                        self.dropped_count += len(chunk)
                        self.failed_flushes += 1
                    return False
                if attempt < self._max_retries:
                    time.sleep(0.05 * (2 ** attempt))
            except Exception as exc:
                logger.debug("Telemetry flush attempt %s failed for %s: %s", attempt + 1, dep_id, exc)
                if attempt < self._max_retries:
                    time.sleep(0.05 * (2 ** attempt))
        return False

    def _requeue_chunk(self, dep_id: str, chunk: List[Dict[str, Any]]) -> None:
        for rec in chunk:
            try:
                self._queue.put_nowait((dep_id, rec))
            except queue.Full:
                with self._lock:
                    self.dropped_count += 1

    def flush(self) -> int:
        client = self._client_ref()
        if client is None:
            return 0
        total_sent = 0
        with self._lock:
            grouped: Dict[str, List[Dict[str, Any]]] = {}
            while True:
                try:
                    dep_id, rec = self._queue.get_nowait()
                    grouped.setdefault(dep_id, []).append(rec)
                except queue.Empty:
                    break
            for dep_id, recs in grouped.items():
                for start in range(0, len(recs), 500):
                    chunk = recs[start : start + 500]
                    if self._send_chunk_with_retry(client, dep_id, chunk):
                        total_sent += len(chunk)
                    else:
                        self.failed_flushes += 1
                        if not self._stop_event.is_set():
                            self._requeue_chunk(dep_id, chunk)
                        else:
                            self.dropped_count += len(chunk)
        return total_sent

    def stop(self) -> int:
        self._stop_event.set()
        sent = 0
        try:
            sent = self.flush()
        except Exception:
            pass
        with self._lock:
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        return sent

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self._flush_interval):
            if not self._queue.empty():
                try:
                    self.flush()
                except Exception as exc:
                    logger.debug("Telemetry background loop flush failed: %s", exc)


class LoadedModel:
    """Hybrid Edge/Remote model handle supporting cached local ONNX inference (<2ms) & auto_monitor telemetry."""

    def __init__(
        self,
        client: "AutoSageClient",
        resolved: Dict[str, Any],
        *,
        onnx_session: Any = None,
        onnx_path: Optional[pathlib.Path] = None,
    ):
        self._client = client
        self.resolved = resolved
        self.project_id: Optional[str] = resolved.get("project_id")
        self.model_name: str = str(resolved.get("registered_model_name") or "")
        self.version: int = int(resolved.get("version") or 1)
        self.stage: str = str(resolved.get("stage") or "production")
        self.artifact_id: Optional[str] = resolved.get("artifact_id")
        self.deployment_id: Optional[str] = resolved.get("deployment_id")
        self.problem_type: str = str(resolved.get("problem_type") or "classification")
        self.feature_columns: List[str] = list(resolved.get("feature_columns") or [])
        self.target_classes: Optional[List[Any]] = resolved.get("target_classes")
        self.decision_threshold: Optional[float] = resolved.get("decision_threshold")
        self.label_map: Optional[Dict[str, Any]] = resolved.get("label_map")
        self._onnx_session = onnx_session
        self.onnx_path = onnx_path

    @property
    def is_local_onnx(self) -> bool:
        return self._onnx_session is not None

    def _apply_post_processing(
        self,
        raw_pred: Any,
        probabilities: Optional[Dict[str, float]],
    ) -> Any:
        pred = raw_pred
        if (
            self.problem_type == "classification"
            and self.decision_threshold is not None
            and probabilities
            and len(probabilities) == 2
        ):
            keys = list(probabilities.keys())
            pos_key = keys[1]
            neg_key = keys[0]
            pred = pos_key if float(probabilities[pos_key]) >= float(self.decision_threshold) else neg_key
        if self.label_map is not None:
            mapped = self.label_map.get(str(pred))
            if mapped is not None:
                pred = mapped
        return pred

    def _predict_local_onnx(self, inputs: Dict[str, Any]) -> Tuple[Any, Optional[float], Optional[Dict[str, float]], float]:
        import numpy as np

        sess_inputs = self._onnx_session.get_inputs()
        feed: Dict[str, Any] = {}
        cols = self.feature_columns or list(inputs.keys())

        if (
            len(sess_inputs) == 1
            and "string" not in str(sess_inputs[0].type).lower()
            and len(sess_inputs[0].shape) >= 2
            and (sess_inputs[0].shape[1] in (None, len(cols)) or len(cols) > 1)
        ):
            vec = []
            for c in cols:
                v = inputs.get(c, 0.0)
                try:
                    vec.append(float(v if v is not None else 0.0))
                except (TypeError, ValueError):
                    vec.append(0.0)
            feed[sess_inputs[0].name] = np.array([vec], dtype=np.float32)
        else:
            for si in sess_inputs:
                val = inputs.get(si.name)
                if "string" in str(si.type).lower():
                    sval = "" if val is None else str(val)
                    feed[si.name] = np.array([[sval]], dtype=object)
                else:
                    try:
                        fval = float(val) if val is not None else float("nan")
                    except (TypeError, ValueError):
                        fval = float("nan")
                    feed[si.name] = np.array([[fval]], dtype=np.float32)

        t0 = time.perf_counter()
        outputs = self._onnx_session.run(None, feed)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        first = outputs[0]
        probability: Optional[float] = None
        probabilities: Optional[Dict[str, float]] = None

        # Handle PyTorch logits vs sklearn label+ZipMap
        if len(outputs) == 1 and hasattr(first, "shape") and len(first.shape) == 2 and first.shape[1] > 1:
            logits = [float(x) for x in first[0]]
            max_l = max(logits)
            exps = [math.exp(x - max_l) for x in logits]
            s = sum(exps) or 1.0
            probs = [e / s for e in exps]
            classes = self.target_classes or list(range(len(probs)))
            probabilities = {str(c): round(float(p), 4) for c, p in zip(classes, probs)}
            best_idx = int(max(range(len(probs)), key=lambda idx: probs[idx]))
            probability = round(float(probs[best_idx]), 4)
            raw_pred: Any = classes[best_idx]
        else:
            raw_val = first[0] if hasattr(first, "__len__") else first
            if hasattr(raw_val, "item"):
                raw_val = raw_val.item()
            raw_pred = raw_val
            if self.problem_type == "classification" and self.target_classes:
                try:
                    idx = int(raw_val)
                    if 0 <= idx < len(self.target_classes):
                        raw_pred = self.target_classes[idx]
                except (TypeError, ValueError):
                    pass
            if len(outputs) >= 2 and outputs[1] is not None:
                prob_obj = outputs[1][0] if hasattr(outputs[1], "__len__") else outputs[1]
                if isinstance(prob_obj, dict):
                    decoded: Dict[str, float] = {}
                    for k, v in prob_obj.items():
                        ckey = str(k)
                        if self.target_classes:
                            try:
                                cidx = int(k)
                                if 0 <= cidx < len(self.target_classes):
                                    ckey = str(self.target_classes[cidx])
                            except (TypeError, ValueError):
                                pass
                        decoded[ckey] = round(float(v), 4)
                    probabilities = decoded
                    if decoded:
                        probability = max(decoded.values())
                elif hasattr(prob_obj, "__len__") and not isinstance(prob_obj, (str, bytes, dict)):
                    decoded_vec: Dict[str, float] = {}
                    for i, v in enumerate(prob_obj):
                        ckey = (
                            str(self.target_classes[i])
                            if self.target_classes and i < len(self.target_classes)
                            else str(i)
                        )
                        v_num = float(v.item() if hasattr(v, "item") else v)
                        decoded_vec[ckey] = round(v_num, 4)
                    probabilities = decoded_vec
                    if decoded_vec:
                        probability = max(decoded_vec.values())

        final_pred = self._apply_post_processing(raw_pred, probabilities)
        return final_pred, probability, probabilities, latency_ms

    def predict(
        self,
        inputs: Optional[Dict[str, Any]] = None,
        *,
        auto_monitor: bool = True,
        entity_id: Optional[str] = None,
        feature_view_id: Optional[str] = None,
    ) -> PredictionResult:
        feat_payload = dict(inputs or {})
        lookup_ms: Optional[float] = None
        cache_hit: Optional[bool] = None
        hydrated_cnt = 0
        backend_used: Optional[str] = None
        if entity_id and feature_view_id:
            res_lookup = self._client.lookup_features(feature_view_id, entity_id)
            lookup_ms = res_lookup.get("lookup_latency_ms")
            cache_hit = res_lookup.get("cache_hit")
            backend_used = res_lookup.get("backend")
            cached_feats = res_lookup.get("features") or {}
            for k, v in cached_feats.items():
                if k not in feat_payload:
                    feat_payload[k] = v
                    hydrated_cnt += 1

        if self._onnx_session is not None:
            pred, prob, probs, lat_ms = self._predict_local_onnx(feat_payload)
            queued = False
            if auto_monitor and self.deployment_id:
                queued = self._client.queue_telemetry(
                    self.deployment_id,
                    {
                        "input": feat_payload,
                        "prediction": pred,
                        "probability": prob,
                        "latency_ms": lat_ms,
                        "source": "edge_onnx",
                    },
                )
            return PredictionResult(
                deployment_id=self.deployment_id or "",
                prediction=pred,
                probability=prob,
                probabilities=probs,
                model_version=f"v{self.version}",
                stage=self.stage,
                latency_ms=lat_ms,
                source="edge_onnx",
                telemetry_queued=queued,
                feature_cache_hit=cache_hit,
                feature_lookup_ms=lookup_ms,
                hydrated_features_count=hydrated_cnt,
                feature_backend=backend_used,
            )

        res = self._client.predict(
            feat_payload,
            deployment_id=self.deployment_id if self._client.api_key and str(self._client.api_key).startswith("sec_live_") else None,
            model=self.model_name,
            stage=self.stage,
            project_id=self.project_id,
            entity_id=entity_id,
            feature_view_id=feature_view_id,
        )
        return res


class AutoSageClient:
    """Official Python SDK client for AutoSage Core Engine."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: Optional[str] = None,
        project_id: Optional[str] = None,
        timeout: float = 30.0,
        http_client: Optional[httpx.Client] = None,
        telemetry_flush_interval: float = 2.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.project_id = project_id
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(base_url=self.base_url, timeout=timeout)
        self._request_lock = threading.Lock()
        self._telemetry = _TelemetryBatcher(self, flush_interval=telemetry_flush_interval)
        self.llm = UnifiedLLMNamespace(self)

    def close(self) -> None:
        self._telemetry.stop()
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "AutoSageClient":
        return self

    def __exit__(self, *_args):
        self.close()

    def _headers(self, include_auth: bool = True) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if include_auth and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request_raw(self, method: str, path: str, include_auth: bool = True, **kwargs) -> httpx.Response:
        url = path if self._client.base_url else f"{self.base_url}{path}"
        headers = {**self._headers(include_auth), **(kwargs.pop("headers", None) or {})}
        with self._request_lock:
            resp = self._client.request(method, url, headers=headers, **kwargs)
        if resp.status_code >= 400:
            detail: Any = resp.text
            try:
                body = resp.json()
                detail = body.get("detail", body)
            except Exception:
                pass
            if resp.status_code == 422 and isinstance(detail, dict) and "failed_gates" in detail:
                raise GovernanceGateError(resp.status_code, detail)
            raise AutoSageAPIError(resp.status_code, detail)
        return resp

    def _request(self, method: str, path: str, include_auth: bool = True, **kwargs) -> Any:
        resp = self._request_raw(method, path, include_auth=include_auth, **kwargs)
        if not resp.content:
            return {}
        return resp.json()

    def queue_telemetry(self, deployment_id: str, record: Dict[str, Any]) -> bool:
        return self._telemetry.enqueue(deployment_id, record)

    def flush_telemetry(self) -> int:
        return self._telemetry.flush()

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health", include_auth=False)

    def load_model(
        self,
        model_name: str,
        *,
        stage: str = "production",
        project_id: Optional[str] = None,
        cache_local: bool = True,
        cache_dir: Optional[Union[str, pathlib.Path]] = None,
    ) -> LoadedModel:
        """Resolve a Registry model stage and optionally cache its ONNX binary locally for <2ms edge scoring."""
        params: Dict[str, str] = {"model": model_name, "stage": stage}
        pid = project_id or self.project_id
        if pid:
            params["project_id"] = pid
        resolved = self._request("GET", "/api/v1/registry/resolve", params=params)

        onnx_session = None
        onnx_path: Optional[pathlib.Path] = None
        if cache_local and resolved.get("onnx_download_url") and resolved.get("artifact_id"):
            try:
                import onnxruntime as ort

                cdir = pathlib.Path(cache_dir) if cache_dir else (pathlib.Path.home() / ".autosage" / "cache")
                cdir.mkdir(parents=True, exist_ok=True)
                artifact_id = str(resolved["artifact_id"])
                onnx_path = cdir / f"{artifact_id}.onnx"
                if not onnx_path.exists() or onnx_path.stat().st_size == 0:
                    resp = self._request_raw("GET", resolved["onnx_download_url"])
                    if not resp.content:
                        raise ValueError("Downloaded empty ONNX model payload")
                    tmp_path = cdir / f".{artifact_id}.{os.getpid()}.{threading.get_ident()}.tmp"
                    try:
                        tmp_path.write_bytes(resp.content)
                        os.replace(tmp_path, onnx_path)
                    except Exception:
                        if tmp_path.exists():
                            try:
                                tmp_path.unlink()
                            except OSError:
                                pass
                        raise
                onnx_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            except Exception:
                onnx_session = None
                onnx_path = None

        return LoadedModel(self, resolved, onnx_session=onnx_session, onnx_path=onnx_path)

    def lookup_features(self, feature_view_id: str, entity_id: str) -> Dict[str, Any]:
        """Lookup cached entity features directly from Redis Online Feature Store (<5ms)."""
        return self._request("GET", f"/api/v1/feature-views/{feature_view_id}/entities/{entity_id}")

    def predict(
        self,
        inputs: Optional[Dict[str, Any]] = None,
        *,
        deployment_id: Optional[str] = None,
        model: Optional[str] = None,
        stage: str = "production",
        project_id: Optional[str] = None,
        entity_id: Optional[str] = None,
        feature_view_id: Optional[str] = None,
    ) -> PredictionResult:
        feat_payload = dict(inputs or {})
        body_extra: Dict[str, Any] = {}
        if entity_id is not None:
            body_extra["entity_id"] = entity_id
        if feature_view_id is not None:
            body_extra["feature_view_id"] = feature_view_id

        if deployment_id:
            if not self.api_key:
                raise ValueError("api_key is required when calling predict with deployment_id")
            data = self._request("POST", f"/api/v1/predict/{deployment_id}", json={"features": feat_payload, **body_extra})
            return PredictionResult.from_dict(data)

        pid = project_id or self.project_id
        if not pid:
            raise ValueError("project_id is required when predicting by model stage")
        data = self._request(
            "POST",
            "/api/v1/inference/predict",
            json={
                "project_id": pid,
                "model_name": model,
                "stage": stage,
                "features": feat_payload,
                **body_extra,
            },
        )
        return PredictionResult.from_dict(data)

    def predict_image(
        self,
        deployment_id: str,
        image: Union[str, pathlib.Path, bytes],
        *,
        filename: Optional[str] = None,
    ) -> PredictionResult:
        """Run Computer Vision inference from an image path or raw image bytes."""
        if not self.api_key:
            raise ValueError("api_key is required for vision deployment inference")
        if isinstance(image, (str, pathlib.Path)):
            path = pathlib.Path(image)
            raw_bytes = path.read_bytes()
            fname = filename or path.name
        else:
            raw_bytes = bytes(image)
            fname = filename or "image.png"

        data = self._request(
            "POST",
            f"/api/v1/vision/predict/{deployment_id}",
            files={"file": (fname, io.BytesIO(raw_bytes), "image/png")},
        )
        return PredictionResult.from_dict(data)

    def predict_batch(
        self,
        records: Sequence[Dict[str, Any]],
        *,
        deployment_id: Optional[str] = None,
        model: Optional[str] = None,
        stage: str = "production",
        project_id: Optional[str] = None,
    ) -> BatchPredictionResult:
        """Run BentoML-style micro-batch inference across up to 500 records."""
        batch = list(records)
        if not batch:
            raise ValueError("records must contain at least one feature dictionary")
        if deployment_id:
            if not self.api_key:
                raise ValueError("api_key is required when calling predict_batch with deployment_id")
            data = self._request(
                "POST",
                f"/api/v1/predict/{deployment_id}/batch",
                json={"records": batch},
            )
            return BatchPredictionResult.from_dict(data)

        pid = project_id or self.project_id
        if not pid:
            raise ValueError("project_id is required when running stage predict_batch")
        data = self._request(
            "POST",
            "/api/v1/inference/predict-batch",
            json={
                "project_id": pid,
                "model_name": model,
                "stage": stage,
                "records": batch,
            },
        )
        return BatchPredictionResult.from_dict(data)

    def predict_images_batch(
        self,
        deployment_id: str,
        images: Sequence[Union[str, pathlib.Path, bytes]],
    ) -> BatchPredictionResult:
        """Run vectorized PyTorch CNN/YOLO micro-batch inference across up to 64 images."""
        if not self.api_key:
            raise ValueError("api_key is required for vision batch inference")
        if not images:
            raise ValueError("images must contain at least one image")
        files_payload = []
        for idx, item in enumerate(images):
            if isinstance(item, (str, pathlib.Path)):
                p = pathlib.Path(item)
                files_payload.append(("files", (p.name, io.BytesIO(p.read_bytes()), "image/png")))
            else:
                files_payload.append(("files", (f"image_{idx}.png", io.BytesIO(bytes(item)), "image/png")))

        data = self._request(
            "POST",
            f"/api/v1/vision/predict/{deployment_id}/batch",
            files=files_payload,
        )
        return BatchPredictionResult.from_dict(data)

    def predict_boxes(
        self,
        deployment_id: str,
        image: Union[str, pathlib.Path, bytes],
        *,
        filename: Optional[str] = None,
    ) -> List[BoundingBox]:
        """Convenience wrapper returning YOLO object detection bounding boxes (supports .label and ['label'])."""
        res = self.predict_image(deployment_id, image, filename=filename)
        return res.boxes

    def llm_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str = "gpt-4o-mini",
        provider: str = "openai",
        temperature: float = 0.3,
        max_tokens: int = 512,
        project_id: Optional[str] = None,
        project_tag: Optional[str] = None,
        redact_pii: bool = True,
        block_injections: bool = True,
        simulate_if_unconfigured: bool = False,
    ) -> Dict[str, Any]:
        """Call AutoSage unified LLM Ops Gateway with PII redaction, injection guard, and cost tracking."""
        pid = project_id or self.project_id
        return self._request(
            "POST",
            "/api/v1/llm/chat/completions",
            json={
                "provider": provider,
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "project_id": pid,
                "project_tag": project_tag,
                "redact_pii": redact_pii,
                "block_injections": block_injections,
                "simulate_if_unconfigured": simulate_if_unconfigured,
            },
        )

    def openai_wrapper(self, provider: str = "openai") -> AutoSageOpenAIWrapper:
        """Return a drop-in OpenAI-compatible client (`wrapper.chat.completions.create(...)`)."""
        return AutoSageOpenAIWrapper(self, provider=provider)

    def log_feedback(
        self,
        deployment_id: str,
        actual: Any,
        *,
        prediction_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/deployments/{deployment_id}/feedback",
            json={
                "prediction_log_id": prediction_id,
                "actual_value": actual,
                "source": "sdk",
                "metadata": metadata or {},
            },
        )

    def get_registry(self, project_id: Optional[str] = None) -> RegistrySummary:
        pid = project_id or self.project_id
        if not pid:
            raise ValueError("project_id is required")
        data = self._request("GET", f"/api/v1/projects/{pid}/registry")
        return RegistrySummary(
            registered_models=data.get("registeredModels", []),
            audit_logs=data.get("auditLogs", []),
            feedback_summary=data.get("feedbackSummary", {}),
        )

    def approve_version(
        self,
        version_id: str,
        *,
        approved: bool = True,
        actor: str = "sdk-reviewer",
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/registry/versions/{version_id}/approve",
            json={"approved": approved, "actor": actor, "notes": notes},
        )

    def promote_version(
        self,
        version_id: str,
        *,
        stage: str = "production",
        actor: str = "sdk",
        force: bool = False,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/registry/versions/{version_id}/promote",
            json={"target_stage": stage, "actor": actor, "force": force, "reason": reason},
        )

    def rollback_version(
        self,
        version_id: str,
        *,
        actor: str = "sdk",
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/api/v1/registry/versions/{version_id}/rollback",
            json={"target_stage": "production", "actor": actor, "reason": reason},
        )

    def start_run(
        self,
        name: str,
        *,
        project_id: Optional[str] = None,
        algorithm: str = "custom-python",
        framework: str = "pytorch",
        problem_type: str = "classification",
        target_column: str = "",
        feature_columns: Optional[List[str]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> SDKRun:
        pid = project_id or self.project_id
        if not pid:
            raise ValueError("project_id is required")
        res = self._request(
            "POST",
            "/api/v1/sdk/runs",
            json={
                "project_id": pid,
                "name": name,
                "algorithm": algorithm,
                "framework": framework,
                "problem_type": problem_type,
                "target_column": target_column,
                "feature_columns": feature_columns or [],
                "params": params or {},
            },
        )
        run = SDKRun(self, run_id=res["run_id"], artifact_id=res["artifact_id"], project_id=pid)
        if params:
            run._params.update(params)
        return run

    def run_pipeline(
        self,
        pipe_fn: PipelineWrapper,
        *args: Any,
        project_id: Optional[str] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Any,
    ) -> PipelineExecutionResult:
        """Execute a @pipeline function and persist its step DAG & cache telemetry to AutoSage."""
        pid = project_id or self.project_id
        if not pid:
            raise ValueError("project_id is required")
        bound = pipe_fn.with_options(client=self, project_id=pid, use_cache=use_cache)
        output, persisted = bound._execute(*args, **kwargs)
        return PipelineExecutionResult.from_dict(persisted, output=output)

    def get_lineage(self, project_id: Optional[str] = None) -> Dict[str, Any]:
        """Fetch full ZenML-style artifact & pipeline DAG lineage for a project."""
        pid = project_id or self.project_id
        if not pid:
            raise ValueError("project_id is required")
        return self._request("GET", f"/api/v1/projects/{pid}/lineage")

    def list_pipelines(self, project_id: Optional[str] = None) -> List[PipelineExecutionResult]:
        """List recorded @pipeline runs for a project."""
        pid = project_id or self.project_id
        if not pid:
            raise ValueError("project_id is required")
        rows = self._request("GET", f"/api/v1/projects/{pid}/pipelines")
        return [PipelineExecutionResult.from_dict(r) for r in rows]


UnifiedClient = AutoSageClient
