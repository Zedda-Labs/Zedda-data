import io
import zipfile

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image

from autosage import AutoSageClient
from helpers import approve_suggested_types, isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p40_") as env:
        yield env


def _build_tabular_csv(rows: int = 60) -> bytes:
    lines = ["f1,f2,label"]
    for i in range(rows):
        f1 = round((i - 30) / 10.0, 2)
        f2 = round(((i * 5) % 17) / 4.0, 2)
        label = "pos" if (f1 + 0.5 * f2) > 0.8 else "neg"
        lines.append(f"{f1},{f2},{label}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_optuna_mlflow_and_onnx_export_inference(isolated_env, monkeypatch, tmp_path):
    """Task 4.0: Real Optuna HPO, real local MLflow tracking, and ONNX export verified with onnxruntime."""
    client, _, _, _ = isolated_env
    from config import settings

    mlflow_db = tmp_path / "mlflow.db"
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", f"sqlite:///{mlflow_db}")

    proj = client.post("/api/v1/projects", json={"name": "Optuna MLflow ONNX"}).json()
    pid = proj["id"]
    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("tab.csv", _build_tabular_csv(), "text/csv")},
    ).json()
    typed_did = approve_suggested_types(client, up["id"])

    tr = client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": typed_did,
            "target_column": "label",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": True,
            "dl_epochs": 5,
            "enable_optuna": True,
            "optuna_trials": 3,
        },
    )
    assert tr.status_code == 202, tr.text
    run_data = wait_for_training_run(client, tr.json()["id"], timeout=120.0)
    assert run_data["status"] == "completed", run_data

    # Verify Optuna metadata & real MLflow run IDs
    lgb_m = next(m for m in run_data["models"] if m["algorithm"] == "LightGBM")
    assert lgb_m["optuna_params"]["enabled"] is True
    assert lgb_m["optuna_params"]["n_trials"] == 3
    assert lgb_m["mlflow_run_id"] is not None

    # Export sklearn Random Forest to ONNX & verify with onnxruntime
    rf_m = next(m for m in run_data["models"] if m["algorithm"] == "Random Forest")
    onnx_res = client.get(f"/api/v1/export/models/{rf_m['id']}/onnx")
    assert onnx_res.status_code == 200, onnx_res.text
    sess = ort.InferenceSession(onnx_res.content, providers=["CPUExecutionProvider"])
    feeds = {
        "f1": np.array([[1.5]], dtype=np.float32),
        "f2": np.array([[2.0]], dtype=np.float32),
    }
    ort_out = sess.run(None, feeds)
    assert len(ort_out) >= 1

    # Export PyTorch Tabular MLP to ONNX bundle (.zip) & verify with onnxruntime
    mlp_m = next(m for m in run_data["models"] if m["algorithm"] == "PyTorch Tabular MLP")
    bundle_res = client.get(f"/api/v1/export/models/{mlp_m['id']}/onnx?bundle=true")
    assert bundle_res.status_code == 200, bundle_res.text
    with zipfile.ZipFile(io.BytesIO(bundle_res.content), "r") as zf:
        assert "model.onnx" in zf.namelist()
        assert "metadata.json" in zf.namelist()
        mlp_sess = ort.InferenceSession(zf.read("model.onnx"), providers=["CPUExecutionProvider"])
        mlp_out = mlp_sess.run(None, {"features": np.array([[1.2, 0.8]], dtype=np.float32)})
        assert mlp_out[0].shape[0] == 1


def test_transfer_learning_mobilenet_and_yolo_object_detection(isolated_env):
    """Task 4.1: MobileNetV3 transfer learning, YOLO ZIP ingestion & detector training, bounding-box prediction, SDK & ONNX."""
    client, _, _, _ = isolated_env

    proj = client.post("/api/v1/projects", json={"name": "Advanced Vision Suite"}).json()
    pid = proj["id"]

    # 1. Classification with MobileNetV3-Small
    cls_samp = client.post(f"/api/v1/vision/{pid}/datasets/sample?samples_per_class=6&task_type=classification").json()
    cls_tr = client.post(
        f"/api/v1/vision/{pid}/train",
        json={
            "dataset_id": cls_samp["dataset"]["id"],
            "epochs": 3,
            "image_size": 64,
            "architecture": "mobilenet_v3_small",
            "pretrained": False,
            "task_type": "classification",
        },
    )
    assert cls_tr.status_code == 202, cls_tr.text
    cls_run = wait_for_training_run(client, cls_tr.json()["id"], timeout=120.0)
    assert cls_run["status"] == "completed", cls_run
    assert "MobileNetV3" in cls_run["models"][0]["algorithm"]

    # 2. YOLO Object Detection sample dataset -> Train CompactYOLODetector -> Deploy -> Predict Boxes & ONNX
    det_samp = client.post(f"/api/v1/vision/{pid}/datasets/sample?samples_per_class=8&task_type=object_detection")
    assert det_samp.status_code == 200, det_samp.text
    det_body = det_samp.json()
    assert det_body["profile"]["taskType"] == "object_detection"
    assert det_body["profile"]["totalBoxes"] >= 16

    det_tr = client.post(
        f"/api/v1/vision/{pid}/train",
        json={
            "dataset_id": det_body["dataset"]["id"],
            "epochs": 4,
            "image_size": 64,
            "architecture": "yolo_detector",
            "task_type": "object_detection",
        },
    )
    assert det_tr.status_code == 202, det_tr.text
    det_run = wait_for_training_run(client, det_tr.json()["id"], timeout=120.0)
    assert det_run["status"] == "completed", det_run
    det_art = det_run["models"][0]
    assert det_art["algorithm"] == "CompactYOLODetector"
    assert "mAP_50" in det_art["metrics"]

    # Export YOLO Detector to ONNX and verify with onnxruntime
    onnx_det = client.get(f"/api/v1/export/models/{det_art['id']}/onnx")
    assert onnx_det.status_code == 200, onnx_det.text
    det_sess = ort.InferenceSession(onnx_det.content, providers=["CPUExecutionProvider"])
    det_ort_out = det_sess.run(None, {"image": np.zeros((1, 3, 64, 64), dtype=np.float32)})
    assert det_ort_out[0].shape[1:3] == (4, 4)

    # Deploy and run bounding-box prediction via REST & SDK predict_boxes()
    dep = client.post(f"/api/v1/projects/{pid}/deploy", json={"model_artifact_id": det_art["id"], "stage": "production"}).json()
    img_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(210, 215, 220)).save(img_buf, format="PNG")

    sdk = AutoSageClient(base_url="http://testserver", api_key=dep["api_key"], project_id=pid, http_client=client)
    boxes = sdk.predict_boxes(dep["id"], img_buf.getvalue(), filename="det_test.png")
    assert len(boxes) >= 1
    assert boxes[0].label in ("scratch_defect", "spot_defect")
    assert len(boxes[0].bbox) == 4
