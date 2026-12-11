import io
import pytest
from PIL import Image

from helpers import isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_client(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p23_") as (client, _, _, _):
        yield client


def test_pytorch_tabular_mlp_classification_and_regression(isolated_client):
    """Verify real PyTorch Tabular MLP trains inside AutoML, saves history, explains, and serves predictions."""
    client = isolated_client

    proj = client.post("/api/v1/projects", json={"name": "Tabular DL Check"}).json()
    project_id = proj["id"]

    lines = ["f1,f2,f3,label,target_reg"]
    for i in range(60):
        f1 = round((i - 30) / 10.0, 2)
        f2 = round(((i * 7) % 19) / 5.0, 2)
        f3 = "high" if i % 2 == 0 else "low"
        label = "pos" if (f1 + 0.5 * f2) > 1.0 else "neg"
        target_reg = round(2.5 * f1 + 1.2 * f2 + (1.0 if f3 == "high" else -1.0), 3)
        lines.append(f"{f1},{f2},{f3},{label},{target_reg}")
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": project_id},
        files={"file": ("dl_data.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 200, up.text
    dataset_id = up.json()["id"]

    # Classification with PyTorch Tabular MLP
    clf_res = client.post(
        f"/api/v1/training/{project_id}/run",
        json={
            "dataset_id": dataset_id,
            "target_column": "label",
            "problem_type": "classification",
            "feature_columns": ["f1", "f2", "f3"],
            "test_size": 0.2,
            "cv_folds": 3,
            "include_neural_network": True,
            "dl_epochs": 10,
        },
    )
    assert clf_res.status_code == 202, clf_res.text
    clf_run = wait_for_training_run(client, clf_res.json()["id"])
    assert clf_run["status"] == "completed", clf_run

    mlp_models = [m for m in clf_run["models"] if m["algorithm"] == "PyTorch Tabular MLP"]
    assert len(mlp_models) == 1
    mlp = mlp_models[0]
    assert mlp["status"] == "trained"
    assert mlp["framework"] == "pytorch"
    assert len(mlp["training_history"]) == 10
    assert "train_loss" in mlp["training_history"][0]

    # Explainability on PyTorch Pipeline (permutation importance + confusion matrix)
    exp = client.post(f"/api/v1/training/runs/{clf_run['id']}/models/{mlp['id']}/explain")
    assert exp.status_code == 200, exp.text
    assert len(exp.json()["permutationImportance"]) == 3
    assert exp.json()["confusionMatrix"] is not None

    # Deploy PyTorch MLP and serve real REST prediction
    dep = client.post(
        f"/api/v1/projects/{project_id}/deploy",
        json={"model_artifact_id": mlp["id"], "stage": "production"},
    )
    assert dep.status_code == 200, dep.text
    dep_id = dep.json()["id"]
    api_key = dep.json()["api_key"]

    pred = client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"features": {"f1": 2.0, "f2": 3.0, "f3": "high"}},
    )
    assert pred.status_code == 200, pred.text
    assert pred.json()["prediction"] in ("pos", "neg")
    assert pred.json()["probability"] is not None

    # Regression with PyTorch Tabular MLP
    reg_res = client.post(
        f"/api/v1/training/{project_id}/run",
        json={
            "dataset_id": dataset_id,
            "target_column": "target_reg",
            "problem_type": "regression",
            "feature_columns": ["f1", "f2", "f3"],
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": True,
            "dl_epochs": 10,
        },
    )
    assert reg_res.status_code == 202, reg_res.text
    reg_run = wait_for_training_run(client, reg_res.json()["id"])
    assert reg_run["status"] == "completed", reg_run
    reg_mlp = next(m for m in reg_run["models"] if m["algorithm"] == "PyTorch Tabular MLP")
    assert reg_mlp["status"] == "trained"
    assert reg_mlp["framework"] == "pytorch"


def test_computer_vision_sample_cnn_training_registry_and_image_inference(isolated_client):
    """Verify Vision dataset ingestion, PyTorch CompactVisionCNN training, governance registration, and image inference."""
    client = isolated_client

    proj = client.post("/api/v1/projects", json={"name": "Wafer Defect CV"}).json()
    project_id = proj["id"]

    # 1. Create synthetic 3-class Vision dataset (12 samples/class = 36 images)
    samp = client.post(f"/api/v1/vision/{project_id}/datasets/sample?samples_per_class=12")
    assert samp.status_code == 200, samp.text
    samp_body = samp.json()
    dataset_id = samp_body["dataset"]["id"]
    assert samp_body["profile"]["totalImages"] == 36
    assert samp_body["profile"]["numClasses"] == 3
    assert len(samp_body["profile"]["thumbnails"]) > 0

    prev = client.get(f"/api/v1/vision/datasets/{dataset_id}/preview")
    assert prev.status_code == 200
    assert prev.json()["classes"] == ["clean_surface", "scratch_defect", "spot_defect"]

    # 2. Train PyTorch CompactVisionCNN asynchronously
    tr = client.post(
        f"/api/v1/vision/{project_id}/train",
        json={"dataset_id": dataset_id, "epochs": 6, "image_size": 48, "learning_rate": 0.005, "test_size": 0.2},
    )
    assert tr.status_code == 202, tr.text
    run_id = tr.json()["id"]
    run_data = wait_for_training_run(client, run_id, timeout=90.0)
    assert run_data["status"] == "completed", run_data
    cnn = run_data["models"][0]
    assert cnn["algorithm"] == "CompactVisionCNN"
    assert cnn["framework"] == "pytorch"
    assert len(cnn["training_history"]) == 6

    # 3. Deploy Vision CNN checkpoint
    dep = client.post(
        f"/api/v1/projects/{project_id}/deploy",
        json={"model_artifact_id": cnn["id"], "stage": "production"},
    )
    assert dep.status_code == 200, dep.text
    dep_id = dep.json()["id"]
    api_key = dep.json()["api_key"]

    # Calling tabular JSON endpoint on vision model gives clear 400 error instead of 500 crash
    bad_tab = client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"features": {"a": 1}},
    )
    assert bad_tab.status_code == 400

    # 4. Predict on real PNG image upload
    img = Image.new("RGB", (48, 48), color=(210, 215, 220))
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    img_bytes = img_buf.getvalue()

    vpred = client.post(
        f"/api/v1/vision/predict/{dep_id}",
        headers={"Authorization": f"Bearer {api_key}"},
        files={"file": ("test_wafer.png", img_bytes, "image/png")},
    )
    assert vpred.status_code == 200, vpred.text
    vp = vpred.json()
    assert vp["prediction"] in ("clean_surface", "scratch_defect", "spot_defect")
    assert set(vp["probabilities"].keys()) == {"clean_surface", "scratch_defect", "spot_defect"}
    assert vp["prediction_id"]

    # 5. Register Vision CNN in Model Governance Registry
    reg = client.post(
        f"/api/v1/projects/{project_id}/registry/register",
        json={
            "model_artifact_id": cnn["id"],
            "registered_model_name": "DefectDetectorCNN",
            "initial_stage": "staging",
        },
    )
    assert reg.status_code == 200, reg.text
    assert reg.json()["registeredModel"]["modelType"] == "vision_cnn"
