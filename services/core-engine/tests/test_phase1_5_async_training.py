import time

import numpy as np
import pytest

from helpers import isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_client(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p15_") as (client, _, _, _):
        yield client


def test_async_training_non_blocking_polling_and_failure_status(isolated_client):
    client = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "AsyncTrainP15"}).json()["id"]

    rng = np.random.default_rng(77)
    lines = ["x1,x2,target"]
    for i in range(60):
        x1 = float(i)
        x2 = float(rng.normal(0, 1))
        t = "high" if x1 > 30 else "low"
        lines.append(f"{x1},{x2:.3f},{t}")

    ds_id = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("async.csv", "\n".join(lines).encode(), "text/csv")},
    ).json()["id"]

    # 1. Start training — must return non-blocking 202 quickly with queued/running status
    t0 = time.monotonic()
    res = client.post(
        f"/api/v1/training/{proj_id}/run",
        json={
            "dataset_id": ds_id,
            "target_column": "target",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 5,
        },
    )
    elapsed = time.monotonic() - t0
    assert res.status_code == 202, res.text
    assert elapsed < 3.0, f"Training POST blocked for {elapsed:.2f}s"
    queued = res.json()
    assert queued["status"] in ("queued", "running")

    # 2. Event loop stays responsive (/health returns 200 right away while training runs)
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    # 3. Poll until completion
    finished = wait_for_training_run(client, queued["id"])
    assert finished["status"] == "completed", finished
    assert len(finished["models"]) >= 3
    assert any(m["is_best"] for m in finished["models"])

    # 4. Bad target column queues 202 and records clean 'failed' status + error message
    bad_res = client.post(
        f"/api/v1/training/{proj_id}/run",
        json={
            "dataset_id": ds_id,
            "target_column": "does_not_exist",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 5,
        },
    )
    assert bad_res.status_code == 202, bad_res.text
    failed = wait_for_training_run(client, bad_res.json()["id"])
    assert failed["status"] == "failed"
    assert failed["error"] and "does_not_exist" in failed["error"]
