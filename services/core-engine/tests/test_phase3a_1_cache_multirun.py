import asyncio
import pathlib
import tempfile
import shutil
import pytest

from helpers import isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p3a1_") as env:
        yield env


def _sample_csv() -> bytes:
    lines = ["id,x1,x2,cat,target"]
    for i in range(40):
        x1 = float(i % 10)
        x2 = float((i * 3) % 8)
        cat = "east" if i % 2 == 0 else "west"
        target = "1" if (x1 + x2) > 7.5 else "0"
        lines.append(f"{i+1},{x1},{x2},{cat},{target}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_step_content_hash_caching_invalidation_and_multi_run_telemetry(isolated_env, monkeypatch):
    client, _, _, storage_dir = isolated_env

    # Configure temporary SQLite-backed MLflow URI cleanly inside isolated test (MLflow 3.x standard)
    mlflow_dir = pathlib.Path(tempfile.mkdtemp(prefix="autosage_mlflow_"))
    try:
        from config import settings
        mlflow_uri = f"sqlite:///{(mlflow_dir / 'mlflow.db').as_posix()}"
        monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", mlflow_uri)

        proj = client.post("/api/v1/projects", json={"name": "Cache & MultiRun"}).json()
        pid = proj["id"]

        up = client.post(
            "/api/v1/datasets/upload",
            data={"project_id": pid},
            files={"file": ("data.csv", _sample_csv(), "text/csv")},
        )
        assert up.status_code == 200
        raw_id = up.json()["id"]

        # 1. Profile caching: fresh -> cached -> force bypass
        p1 = client.post(f"/api/v1/datasets/{raw_id}/profile")
        assert p1.status_code == 200
        assert p1.json()["cached"] is False
        p2 = client.post(f"/api/v1/datasets/{raw_id}/profile")
        assert p2.status_code == 200
        assert p2.json()["cached"] is True
        p3 = client.post(f"/api/v1/datasets/{raw_id}/profile?force=true")
        assert p3.status_code == 200
        assert p3.json()["cached"] is False

        # 2. Cleaning caching + storage-missing invalidation
        steps = [{"type": "drop_column", "column": "id", "params": {}}]
        c1 = client.post(f"/api/v1/datasets/{raw_id}/clean", json={"steps": steps})
        assert c1.status_code == 200, c1.text
        c1_body = c1.json()
        assert c1_body["cached"] is False
        clean_id = c1_body["clean_dataset_id"]

        c2 = client.post(f"/api/v1/datasets/{raw_id}/clean", json={"steps": steps})
        assert c2.status_code == 200
        assert c2.json()["cached"] is True
        assert c2.json()["clean_dataset_id"] == clean_id

        # Physically delete cached clean parquet -> next call MUST invalidate stale cache cleanly
        clean_parquet = storage_dir / settings.S3_BUCKET_DATASETS / f"projects/{pid}/datasets/{clean_id}/clean.parquet"
        if clean_parquet.exists():
            clean_parquet.unlink()
        c3 = client.post(f"/api/v1/datasets/{raw_id}/clean", json={"steps": steps})
        assert c3.status_code == 200
        assert c3.json()["cached"] is False
        assert c3.json()["clean_dataset_id"] != clean_id
        clean_id_valid = c3.json()["clean_dataset_id"]

        # 3. Feature caching
        f_steps = [{"op": "ratio", "sourceColumns": ["x1", "x2"], "outputColumn": "x1_plus_ratio", "params": {"divisor_offset": 1.0}}]
        f1 = client.post(f"/api/v1/datasets/{clean_id_valid}/features", json={"steps": f_steps})
        assert f1.status_code == 200
        assert f1.json()["cached"] is False
        feat_id = f1.json()["dataset_id"]
        f2 = client.post(f"/api/v1/datasets/{clean_id_valid}/features", json={"steps": f_steps})
        assert f2.status_code == 200
        assert f2.json()["cached"] is True
        assert f2.json()["dataset_id"] == feat_id

        # 4. Training caching + multi-run hydration + env snapshot + MLflow tracking
        t_payload = {
            "dataset_id": feat_id,
            "target_column": "target",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": False,
        }
        t1 = client.post(f"/api/v1/training/{pid}/run", json=t_payload)
        assert t1.status_code == 202, t1.text
        r1 = wait_for_training_run(client, t1.json()["id"])
        assert r1["status"] == "completed"
        assert r1["cacheHit"] is False
        assert r1["durationMs"] > 0
        assert r1["envSnapshot"]["python"]
        assert r1["mlflowRunId"]

        # Identical training request returns instant cacheHit=True with same run id
        t2 = client.post(f"/api/v1/training/{pid}/run", json=t_payload)
        assert t2.status_code == 202
        t2_body = t2.json()
        assert t2_body["status"] == "completed"
        assert t2_body["cacheHit"] is True
        assert t2_body["id"] == r1["id"]

        # Force rerun OR changed config creates Run #2 cleanly
        t3 = client.post(f"/api/v1/training/{pid}/run", json={**t_payload, "test_size": 0.25})
        assert t3.status_code == 202
        r2 = wait_for_training_run(client, t3.json()["id"])
        assert r2["status"] == "completed"
        assert r2["id"] != r1["id"]

        # 5. Hydrate project -> preserves BOTH Run #1 and Run #2 + dataset ancestry links
        detail = client.get(f"/api/v1/projects/{pid}").json()
        assert len(detail["training_runs"]) == 2
        ds_by_id = {d["id"]: d for d in detail["datasets"]}
        assert ds_by_id[feat_id]["parent_dataset_id"] == clean_id_valid
        assert ds_by_id[clean_id_valid]["parent_dataset_id"] == raw_id
    finally:
        shutil.rmtree(mlflow_dir, ignore_errors=True)
