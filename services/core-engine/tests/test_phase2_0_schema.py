import asyncio
import pytest
from sqlalchemy import text

from helpers import isolated_app_client


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p20_") as env:
        yield env


def test_phase2_0_schema_tables_columns_and_cascade_delete(isolated_env):
    """Verify Milestone 2 ORM tables, additive columns, and cascade project deletion."""
    client, test_engine, test_session_factory, _ = isolated_env

    async def _inspect_and_seed():
        async with test_engine.connect() as conn:
            tbls = {
                row[0]
                for row in (await conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))).fetchall()
            }
            for expected in (
                "registered_models",
                "model_versions",
                "governance_audit_logs",
                "prediction_feedback",
                "bi_dashboards",
            ):
                assert expected in tbls, f"Missing table {expected}"

            ds_cols = {row[1] for row in (await conn.execute(text("PRAGMA table_info(datasets)"))).fetchall()}
            assert {"modality", "metadata_json"}.issubset(ds_cols)

            ma_cols = {row[1] for row in (await conn.execute(text("PRAGMA table_info(model_artifacts)"))).fetchall()}
            assert {"framework", "artifact_format", "training_history_json"}.issubset(ma_cols)

            dep_cols = {row[1] for row in (await conn.execute(text("PRAGMA table_info(deployments)"))).fetchall()}
            assert {"stage", "model_version_id"}.issubset(dep_cols)

        from models.orm_models import (
            Project,
            RegisteredModel,
            ModelVersion,
            GovernanceAuditLog,
            BIDashboard,
        )
        async with test_session_factory() as session:
            proj = Project(id="proj-p20", name="Phase 2.0 Schema Project", current_stage="source")
            reg = RegisteredModel(
                id="rm-p20",
                project_id="proj-p20",
                name="churn-classifier",
                model_type="tabular_ml",
            )
            mv = ModelVersion(
                id="mv-p20",
                registered_model_id="rm-p20",
                project_id="proj-p20",
                version=1,
                stage="staging",
                algorithm="Random Forest",
                framework="sklearn",
                metrics_json={"accuracy": 0.91},
            )
            log = GovernanceAuditLog(
                id="aud-p20",
                project_id="proj-p20",
                entity_type="model_version",
                entity_id="mv-p20",
                action="registered",
                actor="tester",
                to_stage="staging",
            )
            dash = BIDashboard(
                id="bi-p20",
                project_id="proj-p20",
                name="Executive KPI",
                layout_json={"widgets": []},
            )
            session.add_all([proj, reg, mv, log, dash])
            await session.commit()

    asyncio.run(_inspect_and_seed())

    res = client.delete("/api/v1/projects/proj-p20")
    assert res.status_code == 200, res.text
    assert res.json() == {"deleted": True, "id": "proj-p20"}

    check = client.get("/api/v1/projects/proj-p20")
    assert check.status_code == 404
