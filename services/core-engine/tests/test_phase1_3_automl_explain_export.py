import asyncio
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from helpers import wait_for_training_run


@pytest.fixture()
def isolated_client(monkeypatch):
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="autosage_p13_"))
    db_path = tmp_dir / "test.db"
    storage_dir = tmp_dir / "storage_data"
    storage_dir.mkdir(parents=True, exist_ok=True)

    from config import settings
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setattr(settings, "LOCAL_STORAGE_DIR", str(storage_dir))
    monkeypatch.setattr(settings, "S3_ENDPOINT_URL", "")

    import database
    import main as main_mod
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
    from sqlalchemy.pool import StaticPool
    from sqlalchemy import event

    asyncio.run(database.engine.dispose())
    test_engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        echo=False,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine.sync_engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    database.engine = test_engine
    database.AsyncSessionLocal = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )

    try:
        with TestClient(main_mod.app) as client:
            yield client, tmp_dir
    finally:
        asyncio.run(test_engine.dispose())
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _make_classification_csv() -> bytes:
    rng = np.random.default_rng(7)
    lines = ["age,fare,segment,survived"]
    for i in range(60):
        seg = "vip" if i % 2 == 0 else "std"
        age = float(20 + (i % 35))
        fare = float(80.0 + rng.normal(0, 5) if seg == "vip" else 15.0 + rng.normal(0, 4))
        label = "yes" if (seg == "vip" and fare > 72) or age < 26 else "no"
        lines.append(f"{age},{fare:.2f},{seg},{label}")
    return "\n".join(lines).encode()


def _make_regression_csv_numeric_only() -> bytes:
    rng = np.random.default_rng(11)
    lines = ["sqft,rooms,price"]
    for i in range(50):
        sqft = 900.0 + i * 30.0
        rooms = 2 + (i % 4)
        price = 80000.0 + sqft * 150.0 + rooms * 12000.0 + float(rng.normal(0, 1500))
        lines.append(f"{sqft},{rooms},{price:.1f}")
    return "\n".join(lines).encode()


def test_classification_cv_real_shap_and_runnable_export(isolated_client):
    client, tmp_dir = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "ClassP13"}).json()["id"]

    csv_bytes = _make_classification_csv()
    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("titanic_syn.csv", csv_bytes, "text/csv")},
    ).json()
    ds_id = up["id"]

    # Profile & feature engineer
    client.post(f"/api/v1/datasets/{ds_id}/profile")
    feat = client.post(
        f"/api/v1/datasets/{ds_id}/features",
        json={
            "steps": [
                {"op": "log_transform", "sourceColumns": ["fare"], "outputColumn": "fare_log", "params": {}},
            ]
        },
    ).json()
    feat_ds_id = feat["dataset_id"]

    train_res = client.post(
        f"/api/v1/training/{proj_id}/run",
        json={
            "dataset_id": feat_ds_id,
            "target_column": "survived",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 5,
        },
    )
    assert train_res.status_code in (200, 202), train_res.text
    queued = train_res.json()
    run = wait_for_training_run(client, queued["id"])
    assert run["status"] == "completed", run
    assert len(run["models"]) >= 3
    best_model = next(m for m in run["models"] if m["is_best"])

    # Real SHAP + permutation + ROC/PR/CM explainability
    exp_res = client.post(f"/api/v1/training/runs/{run['id']}/models/{best_model['id']}/explain")
    assert exp_res.status_code == 200, exp_res.text
    exp = exp_res.json()
    assert len(exp["permutationImportance"]) > 0
    assert len(exp["shapSummary"]) > 0
    assert exp["confusionMatrix"] is not None
    assert exp["confusionMatrix"]["labels"] == ["no", "yes"]
    assert exp["rocCurve"] is not None
    assert exp["prCurve"] is not None
    assert len(exp["predictionExamples"]) > 0

    # Export Python script and execute it end-to-end against CSV
    exp_script_res = client.get(f"/api/v1/export/projects/{proj_id}/python")
    assert exp_script_res.status_code == 200, exp_script_res.text
    script_text = exp_script_res.text
    assert "fare_log" in script_text

    run_dir = tmp_dir / "export_exec"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "titanic_syn.csv").write_bytes(csv_bytes)
    script_path = run_dir / "pipeline.py"
    script_path.write_text(script_text, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(run_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Exported script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Example prediction on new data:" in proc.stdout


def test_regression_no_categorical_export_and_clustering_unsupervised(isolated_client):
    client, tmp_dir = isolated_client

    # Regression with ONLY numeric features (verifies available_num + None crash fix)
    reg_proj = client.post("/api/v1/projects", json={"name": "RegNoCat"}).json()["id"]
    reg_csv = _make_regression_csv_numeric_only()
    reg_ds = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": reg_proj},
        files={"file": ("housing_num.csv", reg_csv, "text/csv")},
    ).json()["id"]
    client.post(f"/api/v1/datasets/{reg_ds}/profile")

    reg_train = client.post(
        f"/api/v1/training/{reg_proj}/run",
        json={
            "dataset_id": reg_ds,
            "target_column": "price",
            "problem_type": "regression",
            "test_size": 0.2,
            "cv_folds": 5,
        },
    )
    assert reg_train.status_code in (200, 202), reg_train.text
    reg_run = wait_for_training_run(client, reg_train.json()["id"])
    assert reg_run["status"] == "completed", reg_run
    best_reg = next(m for m in reg_run["models"] if m["is_best"])

    exp_reg = client.post(f"/api/v1/training/runs/{reg_run['id']}/models/{best_reg['id']}/explain").json()
    assert exp_reg["residuals"] is not None
    assert len(exp_reg["residuals"]["predicted"]) > 0

    reg_script = client.get(f"/api/v1/export/projects/{reg_proj}/python").text
    exec_dir = tmp_dir / "reg_exec"
    exec_dir.mkdir(parents=True, exist_ok=True)
    (exec_dir / "housing_num.csv").write_bytes(reg_csv)
    (exec_dir / "reg_pipeline.py").write_text(reg_script, encoding="utf-8")
    proc = subprocess.run([sys.executable, str(exec_dir / "reg_pipeline.py")], cwd=str(exec_dir), capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr

    # Clustering without target_column & mixed categorical + numeric columns
    cl_proj = client.post("/api/v1/projects", json={"name": "ClusterMix"}).json()["id"]
    cl_ds = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": cl_proj},
        files={"file": ("cls_mix.csv", _make_classification_csv(), "text/csv")},
    ).json()["id"]

    cl_train = client.post(
        f"/api/v1/training/{cl_proj}/run",
        json={
            "dataset_id": cl_ds,
            "target_column": None,
            "problem_type": "clustering",
            "test_size": 0.2,
            "cv_folds": 3,
        },
    )
    assert cl_train.status_code in (200, 202), cl_train.text
    cl_run = wait_for_training_run(client, cl_train.json()["id"])
    assert cl_run["status"] == "completed", cl_run
    assert len(cl_run["models"]) >= 5
    best_cl = next(m for m in cl_run["models"] if m["is_best"])
    assert "silhouette" in best_cl["metrics"]

    cl_exp = client.post(f"/api/v1/training/runs/{cl_run['id']}/models/{best_cl['id']}/explain")
    assert cl_exp.status_code == 200, cl_exp.text
    assert len(cl_exp.json()["featureImportance"]) > 0
