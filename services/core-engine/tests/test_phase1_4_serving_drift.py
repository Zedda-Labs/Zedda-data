import json
import re

import numpy as np
import pytest
from helpers import approve_suggested_types, isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_client(monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "PUBLIC_API_URL", "http://127.0.0.1:8000")
    with isolated_app_client(monkeypatch, prefix="autosage_p14_") as (client, _, _, _):
        yield client


def test_cached_serving_label_decode_missing_feature_and_real_drift(isolated_client, monkeypatch):
    client = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "ServingDriftTest"}).json()["id"]

    rng = np.random.default_rng(123)
    lines = ["age,fare,segment,survived"]
    for i in range(60):
        seg = "vip" if i % 2 == 0 else "std"
        age = 22.0 + (i % 25)
        fare = 75.0 + rng.normal(0, 5) if seg == "vip" else 14.0 + rng.normal(0, 3)
        label = "yes" if (seg == "vip" and fare > 70) else "no"
        lines.append(f"{age},{fare:.2f},{seg},{label}")

    raw_ds_id = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("train.csv", "\n".join(lines).encode(), "text/csv")},
    ).json()["id"]
    ds_id = approve_suggested_types(client, raw_ds_id)

    train_res = client.post(
        f"/api/v1/training/{proj_id}/run",
        json={
            "dataset_id": ds_id,
            "target_column": "survived",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 5,
        },
    )
    assert train_res.status_code in (200, 202), train_res.text
    completed_run = wait_for_training_run(client, train_res.json()["id"])
    assert completed_run["status"] == "completed", completed_run
    best_id = next(m["id"] for m in completed_run["models"] if m["is_best"])

    # Deploy
    dep_res = client.post(
        f"/api/v1/projects/{proj_id}/deploy",
        json={"model_artifact_id": best_id},
    )
    assert dep_res.status_code == 200, dep_res.text
    dep = dep_res.json()
    dep_id = dep["id"]
    api_key = dep["api_key"]

    # 1. Verify curl_example uses PUBLIC_API_URL and contains valid JSON payload
    assert "http://127.0.0.1:8000" in dep["curl_example"]
    m = re.search(r"-d '(\{.*\})'", dep["curl_example"])
    assert m is not None
    parsed_payload = json.loads(m.group(1))
    assert "features" in parsed_payload

    # 2. Auth enforcement
    assert client.post(f"/api/v1/predict/{dep_id}", json={"features": {"age": 30}}, headers={"Authorization": "Bearer wrong"}).status_code == 403

    # 3. Verify LRU cache avoids repeated storage reads + missing feature handled cleanly + class decoded
    import storage as s3_mod
    from routers import inference as inf_mod
    inf_mod._MODEL_CACHE.clear()
    download_calls = []
    orig_download = s3_mod.download_file

    def tracked_download(bucket, key):
        download_calls.append(key)
        return orig_download(bucket, key)

    monkeypatch.setattr(s3_mod, "download_file", tracked_download)

    p1 = client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"features": {"age": 28, "fare": 80.0}},  # omitted 'segment' intentionally
    )
    assert p1.status_code == 200, p1.text
    body1 = p1.json()
    assert body1["prediction"] in ("yes", "no")
    assert set(body1["probabilities"].keys()) == {"yes", "no"}
    assert body1["probability"] is not None

    # Repeat calls must hit LRU cache without additional downloads
    for i in range(9):
        pi = client.post(
            f"/api/v1/predict/{dep_id}",
            headers={"Authorization": f"Bearer {api_key}"},
            # Strongly shifted feature distribution vs training baseline (age 22-46, fare 10-85)
            json={"features": {"age": 85 + i, "fare": 900.0 + i * 25, "segment": "enterprise_new"}},
        )
        assert pi.status_code == 200, pi.text

    assert len(download_calls) == 1  # Loaded once from disk, served 10 times via cache!

    # 4. Real PSI + KS + categorical + prediction drift check
    drift_res = client.post(f"/api/v1/projects/{proj_id}/deployments/{dep_id}/drift")
    assert drift_res.status_code == 200, drift_res.text
    drift = drift_res.json()
    assert drift["totalPredictionsAnalyzed"] == 10
    assert drift["overallDriftScore"] > 0.25
    assert drift["driftLevel"] == "high"
    assert len(drift["featureDetails"]) == 3
    age_detail = next(d for d in drift["featureDetails"] if d["feature"] == "age")
    assert age_detail["ksStat"] > 0.5
    assert age_detail["ksPValue"] < 0.05
    assert drift["predictionDrift"]["psi"] >= 0.0
