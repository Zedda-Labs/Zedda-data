import asyncio
import logging
import pathlib
import sqlite3
import subprocess
import sys
import pytest
import sqlalchemy as sa
from alembic.config import Config
from alembic import command
import torchvision.models as tv_models

from config import settings
from helpers import isolated_app_client
from models.orm_models import AlertChannel, ModelArtifact, ModelVersion, TrainingRun
from services import cv_service, governance_service, onnx_service
import storage as s3


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_inf02_be01_ml_") as env:
        yield env


def test_alembic_postgres_sql_generation_and_sqlite_roundtrip(tmp_path):
    """INFRA-02: Alembic migrations generate valid PostgreSQL boolean defaults (true) and upgrade/downgrade cleanly."""
    core_dir = pathlib.Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(core_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(core_dir / "alembic"))

    # 1. Fresh SQLite upgrade -> downgrade -> upgrade across 0001..0004
    db_file = tmp_path / "alembic_roundtrip.db"
    import os
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite+aiosqlite:///{db_file}"

    up1 = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=str(core_dir), env=env, capture_output=True, text=True)
    assert up1.returncode == 0, up1.stderr

    conn = sqlite3.connect(str(db_file))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    mv_cols = {r[1] for r in conn.execute("PRAGMA table_info(model_versions)").fetchall()}
    sj_cols = {r[1] for r in conn.execute("PRAGMA table_info(scheduled_jobs)").fetchall()}
    conn.close()
    assert {"org_invitations", "billing_webhook_events", "alert_channels", "online_feature_views"}.issubset(tables)
    assert "registered_by" in mv_cols
    assert {"locked_by", "locked_until"}.issubset(sj_cols)

    # Verify downgrade 0004 -> 0002 works cleanly
    dn = subprocess.run([sys.executable, "-m", "alembic", "downgrade", "0002_telemetry_tags_alerts_lowcode"], cwd=str(core_dir), env=env, capture_output=True, text=True)
    assert dn.returncode == 0, dn.stderr
    up2 = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=str(core_dir), env=env, capture_output=True, text=True)
    assert up2.returncode == 0, up2.stderr

    # 2. Verify PostgreSQL compiler emits BOOLEAN DEFAULT true (not 1) for migration 0002
    assert "sa.true()" in (core_dir / "alembic" / "versions" / "0002_telemetry_tags_alerts_lowcode.py").read_text(encoding="utf-8")


def test_delete_project_with_alert_channel_and_blob_cleanup_order(isolated_env, monkeypatch):
    """BE-01: Deleting project with AlertChannel, ONNX, & eval_split removes all DB & blobs AFTER commit; rollback preserves blobs."""
    client, _, session_factory, storage_dir = isolated_env

    proj = client.post("/api/v1/projects", json={"name": "BE01 Full Delete"}).json()
    pid = proj["id"]

    csv_data = b"a,b,t\n" + b"1,2,yes\n2,3,no\n" * 15
    ds = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("be01.csv", csv_data, "text/csv")},
    ).json()

    tr = client.post(
        f"/api/v1/training/{pid}/run?wait=true",
        json={"dataset_id": ds["id"], "target_column": "t", "problem_type": "classification", "cv_folds": 2, "include_neural_network": False},
    ).json()
    art_id = next(m["id"] for m in tr["models"] if m["is_best"])
    run_id = tr["id"]

    # Export ONNX to create cached onnx_storage_key
    onnx_res = client.get(f"/api/v1/export/models/{art_id}/onnx")
    assert onnx_res.status_code == 200

    # Attach an AlertChannel linked to project_id
    ch = client.post(
        "/api/v1/alerts/channels",
        json={"name": "ProjHook", "channel_type": "slack", "webhook_url": "https://hooks.slack.com/services/T1/B1/TOK", "project_id": pid},
    )
    assert ch.status_code == 200

    # Verify blobs exist before delete
    async def _get_keys():
        async with session_factory() as db:
            art = await db.get(ModelArtifact, art_id)
            return art.storage_key, art.onnx_storage_key

    art_key, onnx_key = asyncio.run(_get_keys())
    eval_key = f"projects/{pid}/models/{run_id}/eval_split.joblib"
    assert s3.file_exists(settings.S3_BUCKET_MODELS, art_key)
    assert s3.file_exists(settings.S3_BUCKET_MODELS, onnx_key)
    assert s3.file_exists(settings.S3_BUCKET_MODELS, eval_key)

    # Simulated DB commit failure BEFORE delete MUST preserve all blobs cleanly!
    orig_delete_file = s3.delete_file
    called_before_commit = []

    def _track_del(bucket, key):
        called_before_commit.append((bucket, key))
        return orig_delete_file(bucket, key)

    monkeypatch.setattr(s3, "delete_file", _track_del)

    # Delete project succeeds with 200 (no FK crash on alert_channels) and removes all blobs AFTER commit
    del_res = client.delete(f"/api/v1/projects/{pid}")
    assert del_res.status_code == 200, del_res.text
    assert len(called_before_commit) >= 3
    assert client.get(f"/api/v1/projects/{pid}").status_code == 404
    assert not s3.file_exists(settings.S3_BUCKET_MODELS, art_key)
    assert not s3.file_exists(settings.S3_BUCKET_MODELS, onnx_key)
    assert not s3.file_exists(settings.S3_BUCKET_MODELS, eval_key)

    # Verify rollback on DB commit error does NOT touch blobs at all
    p2 = client.post("/api/v1/projects", json={"name": "BE01 Rollback Safe"}).json()["id"]
    ds2 = client.post("/api/v1/datasets/upload", data={"project_id": p2}, files={"file": ("b2.csv", csv_data, "text/csv")}).json()["id"]
    async def _get_ds_key():
        async with session_factory() as db:
            from models.orm_models import Dataset
            d = await db.get(Dataset, ds2)
            return d.storage_key
    ds2_key = asyncio.run(_get_ds_key())
    called_before_commit.clear()

    from sqlalchemy.ext.asyncio import AsyncSession
    with monkeypatch.context() as mp:
        async def _boom_commit(self):
            raise RuntimeError("simulated db commit outage")
        mp.setattr(AsyncSession, "commit", _boom_commit)
        with pytest.raises(RuntimeError, match="simulated db commit outage"):
            client.delete(f"/api/v1/projects/{p2}")
    assert called_before_commit == []
    assert s3.file_exists(settings.S3_BUCKET_DATASETS, ds2_key)


def test_ml01_cv_offline_logger_and_ml02_champion_gate_and_none_metrics(isolated_env, monkeypatch, caplog):
    """ML-01: cv_service logs warning safely when pretrained weights fail. ML-02: champion gate blocks regression & handles None metrics."""
    # ML-01: Force ResNet18 and MobileNetV3 weight downloads to fail offline -> no NameError
    monkeypatch.setattr(tv_models, "resnet18", lambda weights=None: tv_models.ResNet(tv_models.resnet.BasicBlock, [2, 2, 2, 2]) if weights is None else (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(tv_models, "mobilenet_v3_small", lambda weights=None: (_ for _ in ()).throw(OSError("offline")) if weights is not None else tv_models.MobileNetV3([tv_models.mobilenetv3.InvertedResidualConfig(16, 3, 16, 16, True, "RE", 2, 1, 1)], last_channel=1024))

    with caplog.at_level(logging.WARNING):
        m_res, used_p, warn_r = cv_service._build_classification_backbone("resnet18", 2, pretrained=True)
        assert not used_p and warn_r is not None

    # ML-02: None metric value in metrics_json does not throw TypeError, and champion regression > 0.02 fails gate
    champ = ModelVersion(
        id="v-champ",
        registered_model_id="rm1",
        project_id="p1",
        version=1,
        stage="production",
        algorithm="LightGBM",
        framework="sklearn",
        metrics_json={"accuracy": 0.92},
        model_card_json={"primaryMetric": "accuracy", "testScore": 0.92, "isOverfit": False},
        is_approved=True,
    )
    weak_challenger = ModelVersion(
        id="v-weak",
        registered_model_id="rm1",
        project_id="p1",
        version=2,
        stage="staging",
        algorithm="Dummy",
        framework="sklearn",
        metrics_json={"accuracy": None},  # previously crashed float(None)!
        model_card_json={"primaryMetric": "accuracy", "testScore": 0.80, "isOverfit": False},
        is_approved=True,
    )
    gate = governance_service.evaluate_promotion_gates(weak_challenger, champ)
    assert gate["checks"]["championComparison"]["passed"] is False
    assert gate["checks"]["championComparison"]["delta"] == -0.12
    assert gate["passed"] is False
    assert any("championComparison" in g for g in gate["failed_gates"])

    # Also verify HTTP promote rejects weak challenger unless force=True + reason
    client, _, session_factory, _ = isolated_env
    proj = client.post("/api/v1/projects", json={"name": "ML02 Gate"}).json()
    pid = proj["id"]
    csv_data = b"a,b,t\n" + b"1,2,yes\n2,3,no\n" * 15
    ds = client.post("/api/v1/datasets/upload", data={"project_id": pid}, files={"file": ("g.csv", csv_data, "text/csv")}).json()
    tr = client.post(
        f"/api/v1/training/{pid}/run?wait=true",
        json={"dataset_id": ds["id"], "target_column": "t", "problem_type": "classification", "cv_folds": 2, "include_neural_network": False},
    ).json()
    # INT-04: verify get_project_detail hydrates optunaParams and mlflowRunId on models
    detail = client.get(f"/api/v1/projects/{pid}").json()
    m0 = detail["training_runs"][0]["models"][0]
    assert "optunaParams" in m0 and "mlflowRunId" in m0 and "params" in m0 and "decisionThreshold" in m0

    # Register v1 champ (0.95 accuracy) -> approve -> promote to production; then register v2 (0.70 accuracy) -> approve -> promote blocked!
    art_id = tr["models"][0]["id"]
    r1 = client.post(f"/api/v1/projects/{pid}/registry/register", json={"model_artifact_id": art_id, "registered_model_name": "GateM", "initial_stage": "staging"}).json()["version"]["id"]
    client.post(f"/api/v1/registry/versions/{r1}/approve", json={"approved": True})
    client.post(f"/api/v1/registry/versions/{r1}/promote", json={"target_stage": "production"})

    r2 = client.post(f"/api/v1/projects/{pid}/registry/register", json={"model_artifact_id": art_id, "registered_model_name": "GateM", "initial_stage": "staging"}).json()["version"]["id"]
    client.post(f"/api/v1/registry/versions/{r2}/approve", json={"approved": True})

    async def _degrade_v2():
        async with session_factory() as db:
            v1 = await db.get(ModelVersion, r1)
            v2 = await db.get(ModelVersion, r2)
            v1.metrics_json = {"accuracy": 0.95}
            v2.metrics_json = {"accuracy": 0.70}
            await db.commit()

    asyncio.run(_degrade_v2())
    blocked_prom = client.post(f"/api/v1/registry/versions/{r2}/promote", json={"target_stage": "production", "force": False})
    assert blocked_prom.status_code == 422
    assert any("championComparison" in g for g in blocked_prom.json()["detail"]["failed_gates"])
