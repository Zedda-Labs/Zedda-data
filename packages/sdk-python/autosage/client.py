import io
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Union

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
    """Context-managed custom experiment run tracked directly in AutoSage Registry & Leaderboard."""

    def __init__(self, client: "AutoSageClient", run_id: str, artifact_id: str, project_id: str):
        self.client = client
        self.run_id = run_id
        self.artifact_id = artifact_id
        self.project_id = project_id
        self._metrics: Dict[str, float] = {}
        self._params: Dict[str, Any] = {}
        self._history: List[Dict[str, Any]] = []
        self._finished = False

    def log_params(self, params: Dict[str, Any]) -> "SDKRun":
        self._params.update(params)
        self.client._request("PATCH", f"/api/v1/sdk/runs/{self.run_id}", json={"params": self._params})
        return self

    def log_metrics(self, metrics: Dict[str, float]) -> "SDKRun":
        cleaned = {k: float(v) for k, v in metrics.items()}
        self._metrics.update(cleaned)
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
        artifact_format: str = "joblib",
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
        self._finished = True
        return res

    def __enter__(self) -> "SDKRun":
        return self

    def __exit__(self, exc_type, exc_val, _tb):
        if exc_type is not None:
            if not self._finished:
                self.finish(status="failed", error_message=str(exc_val))
            return False
        if not self._finished:
            self.finish(status="completed")
        return False


class _OpenAIChatCompletionsShim:
    def __init__(self, client: "AutoSageClient", default_provider: str = "openai"):
        self._client = client
        self._default_provider = default_provider

    def create(
        self,
        *,
        model: str = "gpt-4o-mini",
        messages: List[Dict[str, str]],
        provider: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        project_id: Optional[str] = None,
        redact_pii: bool = True,
        block_injections: bool = True,
        simulate_if_unconfigured: bool = False,
    ) -> Dict[str, Any]:
        return self._client.llm_chat(
            messages=messages,
            model=model,
            provider=provider or self._default_provider,
            temperature=temperature,
            max_tokens=max_tokens,
            project_id=project_id,
            redact_pii=redact_pii,
            block_injections=block_injections,
            simulate_if_unconfigured=simulate_if_unconfigured,
        )


class _OpenAIChatNamespace:
    def __init__(self, client: "AutoSageClient", default_provider: str = "openai"):
        self.completions = _OpenAIChatCompletionsShim(client, default_provider=default_provider)


class AutoSageOpenAIWrapper:
    """Drop-in OpenAI-compatible client (`client.chat.completions.create(...)`) routed through AutoSage LLM Gateway."""

    def __init__(self, autosage_client: "AutoSageClient", provider: str = "openai"):
        self.chat = _OpenAIChatNamespace(autosage_client, default_provider=provider)


class AutoSageClient:
    """Official Python SDK client for AutoSage Core Engine."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: Optional[str] = None,
        project_id: Optional[str] = None,
        timeout: float = 30.0,
        http_client: Optional[httpx.Client] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.project_id = project_id
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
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

    def _request(self, method: str, path: str, include_auth: bool = True, **kwargs) -> Any:
        url = path if self._client.base_url else f"{self.base_url}{path}"
        headers = {**self._headers(include_auth), **(kwargs.pop("headers", None) or {})}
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
        if not resp.content:
            return {}
        return resp.json()

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health", include_auth=False)

    def predict(
        self,
        inputs: Dict[str, Any],
        *,
        deployment_id: Optional[str] = None,
        model: Optional[str] = None,
        stage: str = "production",
        project_id: Optional[str] = None,
    ) -> PredictionResult:
        if deployment_id:
            if not self.api_key:
                raise ValueError("api_key is required when calling predict with deployment_id")
            data = self._request("POST", f"/api/v1/predict/{deployment_id}", json={"features": inputs})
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
                "features": inputs,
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
    ) -> Dict[str, Any]:
        """Run vectorized PyTorch CNN micro-batch inference across up to 64 images."""
        if not self.api_key:
            raise ValueError("api_key is required for vision deployment batch inference")
        if not images:
            raise ValueError("images must contain at least one image path or bytes payload")

        multipart_files = []
        for idx, item in enumerate(images):
            if isinstance(item, (str, pathlib.Path)):
                path = pathlib.Path(item)
                raw_bytes = path.read_bytes()
                fname = path.name
            else:
                raw_bytes = bytes(item)
                fname = f"image_{idx}.png"
            multipart_files.append(("files", (fname, io.BytesIO(raw_bytes), "image/png")))

        return self._request(
            "POST",
            f"/api/v1/vision/predict/{deployment_id}/batch",
            files=multipart_files,
        )

    def predict_boxes(
        self,
        deployment_id: str,
        image: Union[str, pathlib.Path, bytes],
        *,
        filename: Optional[str] = None,
    ) -> List[BoundingBox]:
        """Run Object Detection inference and return predicted BoundingBox instances."""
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
