"""Lazy package exports preserving backward compatibility without eager heavy ML/DL startup imports."""

from importlib import import_module

_EXPORT_MAP = {
    "load_to_polars": ("services.data_service", "load_to_polars"),
    "detect_format": ("services.data_service", "detect_format"),
    "profile_dataframe": ("services.data_service", "profile_dataframe"),
    "apply_cleaning_steps": ("services.data_service", "apply_cleaning_steps"),
    "generate_auto_cleaning_steps": ("services.data_service", "generate_auto_cleaning_steps"),
    "get_preview": ("services.data_service", "get_preview"),
    "run_automl": ("services.ml_service", "run_automl"),
    "deserialize_pipeline": ("services.ml_service", "deserialize_pipeline"),
    "serialize_pipeline": ("services.ml_service", "_serialize_pipeline"),
    "compute_psi": ("services.drift_service", "compute_psi"),
    "classify_psi": ("services.drift_service", "classify_psi"),
    "compute_full_drift_report": ("services.drift_service", "compute_full_drift_report"),
    "extract_baseline_distributions": ("services.drift_service", "extract_baseline_distributions"),
    "generate_python_script": ("services.code_export_service", "generate_python_script"),
}


def __getattr__(name: str):
    if name in _EXPORT_MAP:
        mod_name, attr_name = _EXPORT_MAP[name]
        mod = import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
