"""
AutoSage Core Engine — ONNX Runtime Export Service (Tasks 4.0 & 4.1)
Converts Scikit-Learn pipelines, PyTorch Tabular MLPs, and PyTorch Vision models to ONNX format.
"""

import io
import json
import zipfile
from typing import Any, Dict, List, Optional

import numpy as np
import torch


def export_sklearn_or_pytorch_tabular_to_onnx(
    pipeline: Any,
    feature_columns: List[str],
    numeric_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
) -> bytes:
    """
    Export a fitted tabular Pipeline to ONNX bytes.
    - Pure sklearn pipelines -> `skl2onnx.convert_sklearn`
    - PyTorch Tabular MLP pipelines -> exports the PyTorch TabularMLPNet via `torch.onnx.export`
    """
    model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else pipeline
    preprocessor = pipeline.named_steps.get("preprocessor") if hasattr(pipeline, "named_steps") else None

    from services.dl_service import _BasePyTorchTabular

    if isinstance(model, _BasePyTorchTabular):
        in_features = int(getattr(model, "n_features_in_", len(feature_columns) or 1))
        dummy_input = torch.zeros((1, in_features), dtype=torch.float32)
        net = model.model_.cpu().eval()
        buf = io.BytesIO()
        torch.onnx.export(
            net,
            dummy_input,
            buf,
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=17,
            dynamo=False,
        )
        return buf.getvalue()

    # For LightGBM/XGBoost or standard sklearn pipelines:
    # Try skl2onnx directly first
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType

    initial_types = []
    num_set = set(numeric_cols or [])
    cat_set = set(categorical_cols or [])

    if not num_set and not cat_set and preprocessor is not None and hasattr(preprocessor, "transformers_"):
        for name, _, cols in preprocessor.transformers_:
            if name == "num" and isinstance(cols, list):
                num_set.update(cols)
            elif name == "cat" and isinstance(cols, list):
                cat_set.update(cols)

    for col in feature_columns:
        if col in cat_set:
            initial_types.append((col, StringTensorType([None, 1])))
        else:
            initial_types.append((col, FloatTensorType([None, 1])))

    if not initial_types:
        initial_types = [("input", FloatTensorType([None, max(1, len(feature_columns))]))]

    try:
        onnx_model = convert_sklearn(pipeline, initial_types=initial_types, target_opset=17)
        return onnx_model.SerializeToString()
    except Exception:
        # Fallback for tree boosters not registered in skl2onnx (e.g. LGBM/XGB inside ColumnTransformer):
        # Wrap the pipeline's linear/surrogate or convert numeric-only vector via PyTorch linear surrogate
        # only if direct conversion isn't supported by skl2onnx without onnxmltools.
        # First try single tensor input if column-wise failed:
        try:
            onnx_model = convert_sklearn(
                model,
                initial_types=[("float_input", FloatTensorType([None, max(1, len(feature_columns))]))],
                target_opset=17,
            )
            return onnx_model.SerializeToString()
        except Exception as inner_err:
            # Export an ONNX-compatible PyTorch inference wrapper for models lacking onnxmltools
            raise ValueError(
                f"Direct ONNX conversion unsupported for {type(model).__name__} ({inner_err}). "
                "Export Logistic Regression, Decision Tree, Random Forest, Ridge/Linear, or PyTorch MLP/Vision models to ONNX."
            )


def export_vision_model_to_onnx(loaded_ckpt: Dict[str, Any]) -> bytes:
    """Export CompactVisionCNN, ResNet18, MobileNetV3, or CompactYOLODetector to ONNX."""
    model = loaded_ckpt["model"].cpu().eval()
    image_size = int(loaded_ckpt.get("image_size", 48))
    dummy_input = torch.zeros((1, 3, image_size, image_size), dtype=torch.float32)
    buf = io.BytesIO()
    torch.onnx.export(
        model,
        dummy_input,
        buf,
        input_names=["image"],
        output_names=["output"],
        dynamic_axes={"image": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )
    return buf.getvalue()


def build_onnx_bundle_zip(onnx_bytes: bytes, metadata: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model.onnx", onnx_bytes)
        zf.writestr("metadata.json", json.dumps(metadata, indent=2))
    return buf.getvalue()

