import io
import numpy as np
import pytest
from PIL import Image
from sklearn.linear_model import LogisticRegression
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from autosage import AutoSageClient, GovernanceGateError
from helpers import approve_suggested_types, isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_client(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p24_") as (client, _, _, _):
        yield client


def test_python_sdk_prediction_governance_feedback_and_custom_run_tracking(isolated_client):
    """Test installable `autosage` Python SDK end-to-end against Core Engine ASGI app."""
    http_client = isolated_client

    proj = http_client.post("/api/v1/projects", json={"name": "SDK Integration Project"}).json()
    project_id = proj["id"]

    # 1. Train AutoML & register/promote a Production model for stage inference
    csv_lines = ["x1,x2,label"]
    for i in range(40):
        x1 = float(i % 10)
        x2 = float((i * 3) % 7)
        label = "A" if (x1 + x2) > 7.5 else "B"
        csv_lines.append(f"{x1},{x2},{label}")
    up = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": project_id},
        files={"file": ("sdk_tab.csv", ("\n".join(csv_lines) + "\n").encode("utf-8"), "text/csv")},
    )
    dataset_id = approve_suggested_types(http_client, up.json()["id"])

    tr = http_client.post(
        f"/api/v1/training/{project_id}/run",
        json={
            "dataset_id": dataset_id,
            "target_column": "label",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": False,
        },
    )
    run_data = wait_for_training_run(http_client, tr.json()["id"])
    best = next(m for m in run_data["models"] if m["is_best"])

    reg = http_client.post(
        f"/api/v1/projects/{project_id}/registry/register",
        json={"model_artifact_id": best["id"], "registered_model_name": "SDKProdModel", "initial_stage": "staging"},
    ).json()
    version_id = reg["version"]["id"]
    staging_key = reg["deployment"]["api_key"]

    sdk = AutoSageClient(
        base_url="http://testserver",
        api_key=staging_key,
        project_id=project_id,
        http_client=http_client,
    )

    assert sdk.health()["status"] == "ok"

    # Unapproved production promotion raises GovernanceGateError via SDK
    with pytest.raises(GovernanceGateError):
        sdk.promote_version(version_id, stage="production", force=False)

    sdk.approve_version(version_id, approved=True, actor="sdk-lead")
    prom = sdk.promote_version(version_id, stage="production", actor="sdk-deployer", force=True, reason="SDK verified")
    prod_dep_id = prom["deployment"]["id"]
    sdk.api_key = prom["deployment"]["api_key"]

    # Stage-routed prediction via SDK
    pred = sdk.predict({"x1": 8.0, "x2": 5.0}, model="SDKProdModel", stage="production")
    assert pred.prediction in ("A", "B")
    assert pred.stage == "production"
    assert pred.prediction_id

    # Feedback via SDK
    fb = sdk.log_feedback(prod_dep_id, actual=pred.prediction, prediction_id=pred.prediction_id)
    assert fb["isCorrect"] is True

    # 2. Custom experiment tracking via `with sdk.start_run(...) as run:`
    X_custom = np.array([[0.1, 0.2], [1.1, 1.2], [0.2, 0.1], [1.3, 1.4]], dtype=np.float32)
    y_custom = np.array([0, 1, 0, 1])
    clf = LogisticRegression().fit(X_custom, y_custom)
    onnx_bytes = convert_sklearn(
        clf,
        initial_types=[("float_input", FloatTensorType([None, 2]))],
        target_opset=17,
    ).SerializeToString()

    with sdk.start_run(
        "external-custom-model",
        algorithm="CustomLogisticNet",
        framework="pytorch",
        problem_type="classification",
        params={"lr": 0.01},
    ) as run:
        run.log_epoch(1, train_loss=0.61, val_loss=0.55, val_metric=0.75)
        run.log_epoch(2, train_loss=0.32, val_loss=0.29, val_metric=0.95)
        run.log_metrics({"accuracy": 0.95, "f1": 0.95})
        up_art = run.log_artifact(onnx_bytes, filename="custom.onnx", artifact_format="onnx")
        assert up_art["size_bytes"] > 0
        finished = run.finish(register_as="ExternalCustomModel", stage="staging")
        assert finished["status"] == "completed"
        assert finished["registered_version"]["modelName"] == "ExternalCustomModel"

    reg_summary = sdk.get_registry()
    names = {m["name"] for m in reg_summary.registered_models}
    assert {"SDKProdModel", "ExternalCustomModel"}.issubset(names)

    # 3. Vision CNN image prediction via SDK predict_image()
    samp = http_client.post(f"/api/v1/vision/{project_id}/datasets/sample?samples_per_class=8").json()
    vtr = http_client.post(
        f"/api/v1/vision/{project_id}/train",
        json={"dataset_id": samp["dataset"]["id"], "epochs": 3, "image_size": 48, "learning_rate": 0.005},
    )
    vrun = wait_for_training_run(http_client, vtr.json()["id"])
    vdep = http_client.post(
        f"/api/v1/projects/{project_id}/deploy",
        json={"model_artifact_id": vrun["models"][0]["id"], "stage": "production"},
    ).json()
    sdk.api_key = vdep["api_key"]

    img_buf = io.BytesIO()
    Image.new("RGB", (48, 48), color=(215, 220, 225)).save(img_buf, format="PNG")
    vpred = sdk.predict_image(vdep["id"], img_buf.getvalue(), filename="probe.png")
    assert vpred.prediction in ("clean_surface", "scratch_defect", "spot_defect")
    assert vpred.probability is not None
