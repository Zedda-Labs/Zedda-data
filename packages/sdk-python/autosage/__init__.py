from autosage.client import AutoSageClient, AutoSageOpenAIWrapper, LoadedModel, SDKRun, UnifiedClient
from autosage.exceptions import AutoSageError, AutoSageAPIError, GovernanceGateError
from autosage.models import (
    BatchPredictionItem,
    BatchPredictionResult,
    BoundingBox,
    PipelineExecutionResult,
    PipelineStepResult,
    PredictionResult,
    RegistrySummary,
)
import importlib.metadata
import pathlib

from autosage.pipeline import PipelineWrapper, StepWrapper, pipeline, step


def _resolve_version() -> str:
    here = pathlib.Path(__file__).resolve()
    candidates = [here.parent / "VERSION"]
    if len(here.parents) > 3:
        candidates.append(here.parents[3] / "VERSION")
    for path in candidates:
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    try:
        return importlib.metadata.version("autosage")
    except Exception:
        return "0.5.0"


__version__ = _resolve_version()

__all__ = [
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
