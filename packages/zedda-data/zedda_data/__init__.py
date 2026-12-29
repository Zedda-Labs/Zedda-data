"""
zedda-data — One-Command Local MLOps Studio & Unified Developer SDK.

Re-exports the AutoSage / Zedda Python SDK primitives (`UnifiedClient`,
`AutoSageClient`, `@pipeline`, `@step`, etc.) so both `from zedda_data import ...`
and `from autosage import ...` work seamlessly.
"""

from __future__ import annotations

import importlib.metadata
import pathlib
import sys


def _resolve_version() -> str:
    here = pathlib.Path(__file__).resolve()
    candidates = [
        here.parent / "_engine" / "VERSION",
        here.parent / "VERSION",
    ]
    if len(here.parents) > 3:
        candidates.append(here.parents[3] / "VERSION")
    for path in candidates:
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    try:
        return importlib.metadata.version("zedda-data")
    except Exception:
        return "0.5.0"


__version__ = _resolve_version()


def _ensure_sdk_importable() -> None:
    try:
        import autosage  # noqa: F401
        return
    except ImportError:
        pass

    # Editable monorepo fallback: resolve <repo>/packages/sdk-python
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "packages" / "sdk-python"
        if (candidate / "autosage" / "__init__.py").is_file():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return


_ensure_sdk_importable()

from autosage import (  # noqa: E402
    AutoSageAPIError,
    AutoSageClient,
    AutoSageError,
    AutoSageOpenAIWrapper,
    BatchPredictionItem,
    BatchPredictionResult,
    BoundingBox,
    GovernanceGateError,
    LoadedModel,
    PipelineExecutionResult,
    PipelineStepResult,
    PipelineWrapper,
    PredictionResult,
    RegistrySummary,
    SDKRun,
    StepWrapper,
    UnifiedClient,
    pipeline,
    step,
)

__all__ = [
    "__version__",
    "AutoSageClient",
    "UnifiedClient",
    "LoadedModel",
    "AutoSageOpenAIWrapper",
    "SDKRun",
    "BoundingBox",
    "PredictionResult",
    "BatchPredictionItem",
    "BatchPredictionResult",
    "RegistrySummary",
    "PipelineStepResult",
    "PipelineExecutionResult",
    "PipelineWrapper",
    "StepWrapper",
    "pipeline",
    "step",
    "AutoSageError",
    "AutoSageAPIError",
    "GovernanceGateError",
]
