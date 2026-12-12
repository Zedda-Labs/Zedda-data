import base64
import io

import httpx
import pytest
from PIL import Image

from autosage import AutoSageClient
from helpers import isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p3a3_") as env:
        yield env


def _tabular_csv() -> bytes:
    lines = ["f1,f2,cat,target"]
    for i in range(48):
        f1 = float((i % 12) + 1)
        f2 = float(((i * 5) % 10) + 1)
        cat = "high" if (f1 + f2) > 10 else "low"
        target = "pos" if (f1 + f2) > 10.5 else "neg"
        lines.append(f"{f1},{f2},{cat},{target}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    im = Image.new("RGB", (48, 48), color=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class _ClientTransport(httpx.BaseTransport):
    def __init__(self, test_client):
        self._tc = test_client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        res = self._tc.request(
            method=request.method,
            url=str(request.url.raw_path.decode("ascii")),
            content=body,
            headers=dict(request.headers),
        )
        return httpx.Response(status_code=res.status_code, content=res.content, headers=dict(res.headers))


def test_tabular_mlp_stage_and_vision_micro_batch_inference(isolated_env):
    client, _, _, _ = isolated_env

    proj = client.post("/api/v1/projects", json={"name": "Batch Serving Benchmarks"}).json()
    pid = proj["id"]

    # 1. Tabular dataset + AutoML + PyTorch Tabular MLP
    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("tabular.csv", _tabular_csv(), "text/csv")},
    )
    assert up.status_code == 200
    ds_id = up.json()["id"]

    tr = client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": ds_id,
            "target_column": "target",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": True,
            "dl_epochs": 6,
        },
    )
    assert tr.status_code == 202, tr.text
    run_data = wait_for_training_run(client, tr.json()["id"], timeout=90.0)
    assert run_data["status"] == "completed", run_data

    mlp = next(m for m in run_data["models"] if m["algorithm"] == "PyTorch Tabular MLP")
    best = next(m for m in run_data["models"] if m.get("is_best"))

    # Deploy PyTorch MLP directly
    dep_mlp = client.post(
        f"/api/v1/projects/{pid}/deploy",
        json={"model_artifact_id": mlp["id"], "stage": "production"},
    )
    assert dep_mlp.status_code == 200, dep_mlp.text
    mlp_dep_id = dep_mlp.json()["id"]
    mlp_key = dep_mlp.json()["api_key"]

    # Register & stage best tabular model for stage-routed batch check
    reg = client.post(
        f"/api/v1/projects/{pid}/registry/register",
        json={
            "model_artifact_id": best["id"],
            "registered_model_name": "batch-clf",
            "initial_stage": "staging",
            "actor": "ml-engineer",
        },
    )
    assert reg.status_code == 200, reg.text
    staging_key = reg.json()["deployment"]["api_key"]

    records = [
        {"f1": 1.0, "f2": 1.0, "cat": "low"},
        {"f1": 11.0, "f2": 9.0, "cat": "high"},
        {"f1": 2.0, "f2": 3.0},  # intentionally missing `cat` -> imputed cleanly
        {"f1": 10.0, "f2": 8.0, "cat": "high"},
        {"f1": 1.5, "f2": 2.0, "cat": "low"},
        {"f1": 12.0, "f2": 9.5, "cat": "high"},
    ]

    # Single baseline predictions for positional parity verification
    s0 = client.post(
        f"/api/v1/predict/{mlp_dep_id}",
        headers={"Authorization": f"Bearer {mlp_key}"},
        json={"features": records[0]},
    )
    s1 = client.post(
        f"/api/v1/predict/{mlp_dep_id}",
        headers={"Authorization": f"Bearer {mlp_key}"},
        json={"features": records[1]},
    )
    assert s0.status_code == 200 and s1.status_code == 200

    # Micro-batch HTTP call on PyTorch MLP
    b_mlp = client.post(
        f"/api/v1/predict/{mlp_dep_id}/batch",
        headers={"Authorization": f"Bearer {mlp_key}"},
        json={"records": records},
    )
    assert b_mlp.status_code == 200, b_mlp.text
    b_body = b_mlp.json()
    assert b_body["count"] == len(records)
    assert [p["index"] for p in b_body["predictions"]] == list(range(len(records)))
    assert b_body["predictions"][0]["prediction"] == s0.json()["prediction"]
    assert b_body["predictions"][1]["prediction"] == s1.json()["prediction"]
    for item in b_body["predictions"]:
        assert item["prediction"] in ("pos", "neg")
        assert 0.0 <= item["probability"] <= 1.0
        assert abs(sum(item["probabilities"].values()) - 1.0) < 0.02

    # Deployment metrics updated for 2 single + 6 batch = 8 predictions
    deps = client.get(f"/api/v1/projects/{pid}/deployments").json()
    mlp_dep_stat = next(d for d in deps if d["id"] == mlp_dep_id)
    assert mlp_dep_stat["totalPredictions"] == 8

    # SDK stage-routed batch prediction
    sdk = AutoSageClient(base_url="http://testserver", api_key=staging_key, project_id=pid)
    sdk._client = httpx.Client(base_url="http://testserver", transport=_ClientTransport(client))

    try:
        stage_batch = sdk.predict_batch(records, model="batch-clf", stage="staging")
        assert stage_batch.count == len(records)
        assert stage_batch.stage == "staging"
        assert all(p.prediction in ("pos", "neg") for p in stage_batch.predictions)

        # 2. Vision CNN sample dataset -> train -> deploy -> batch inference
        samp = client.post(f"/api/v1/vision/{pid}/datasets/sample?samples_per_class=10")
        assert samp.status_code == 200, samp.text
        vis_ds_id = samp.json()["dataset"]["id"]

        vis_tr = client.post(
            f"/api/v1/vision/{pid}/train",
            json={"dataset_id": vis_ds_id, "epochs": 4, "image_size": 48, "learning_rate": 0.005, "test_size": 0.2},
        )
        assert vis_tr.status_code == 202, vis_tr.text
        vis_run = wait_for_training_run(client, vis_tr.json()["id"], timeout=90.0)
        assert vis_run["status"] == "completed", vis_run
        cnn = vis_run["models"][0]

        dep_vis = client.post(
            f"/api/v1/projects/{pid}/deploy",
            json={"model_artifact_id": cnn["id"], "stage": "production"},
        )
        assert dep_vis.status_code == 200, dep_vis.text
        vis_dep_id = dep_vis.json()["id"]
        vis_key = dep_vis.json()["api_key"]

        # Calling tabular batch endpoint on a Vision model fails cleanly with 400
        bad_tab_batch = client.post(
            f"/api/v1/predict/{vis_dep_id}/batch",
            headers={"Authorization": f"Bearer {vis_key}"},
            json={"records": [{"a": 1}]},
        )
        assert bad_tab_batch.status_code == 400

        imgs = [
            _png_bytes((220, 220, 220)),
            _png_bytes((40, 40, 210)),
            _png_bytes((210, 45, 45)),
        ]

        # Single baseline image prediction for img[0]
        v_single = client.post(
            f"/api/v1/vision/predict/{vis_dep_id}",
            headers={"Authorization": f"Bearer {vis_key}"},
            files={"file": ("single_0.png", imgs[0], "image/png")},
        )
        assert v_single.status_code == 200, v_single.text

        # JSON base64 vision micro-batch
        b64_payload = [base64.b64encode(im).decode("ascii") for im in imgs]
        vis_b_json = client.post(
            f"/api/v1/vision/predict/{vis_dep_id}/batch",
            headers={"Authorization": f"Bearer {vis_key}"},
            json={"images_base64": b64_payload},
        )
        assert vis_b_json.status_code == 200, vis_b_json.text
        vb_body = vis_b_json.json()
        assert vb_body["count"] == 3
        assert vb_body["predictions"][0]["prediction"] == v_single.json()["prediction"]

        # SDK multipart vision micro-batch
        sdk_vis = AutoSageClient(base_url="http://testserver", api_key=vis_key, project_id=pid)
        sdk_vis._client = httpx.Client(base_url="http://testserver", transport=_ClientTransport(client))
        try:
            vb_sdk = sdk_vis.predict_images_batch(vis_dep_id, imgs)
            assert vb_sdk["count"] == 3
            assert vb_sdk["predictions"][0]["prediction"] == v_single.json()["prediction"]
            assert [p["index"] for p in vb_sdk["predictions"]] == [0, 1, 2]

            deps_after = client.get(f"/api/v1/projects/{pid}/deployments").json()
            vis_dep_stat = next(d for d in deps_after if d["id"] == vis_dep_id)
            assert vis_dep_stat["totalPredictions"] == 7  # 1 single + 3 JSON batch + 3 SDK multipart batch
        finally:
            sdk_vis.close()
    finally:
        sdk.close()
