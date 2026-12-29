"""Regression tests for PERF-02: constant query counts (no N+1) and hot-table indexes."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from sqlalchemy import event, inspect

import database
from helpers import isolated_app_client
from models.orm_models import (
    ModelArtifact,
    ModelVersion,
    Organization,
    OrgMembership,
    Project,
    RegisteredModel,
    TrainingRun,
    User,
    utc_now,
)
from services import auth_service


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_perf02_") as env:
        yield env


def _count_queries(engine, fn) -> int:
    queries: list[str] = []

    def _listener(conn, cursor, statement, parameters, context, executemany):
        norm = statement.strip().upper()
        if norm.startswith("SELECT"):
            queries.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", _listener)
    try:
        fn()
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _listener)
    return len(queries)


def test_perf02_no_n_plus_one_queries_across_projects_registry_and_auth(isolated_env):
    client, _, session_factory, _ = isolated_env

    org_ids = [f"org-{i}-{uuid.uuid4().hex[:6]}" for i in range(6)]
    user_id = f"user-{uuid.uuid4().hex[:8]}"
    project_id = f"proj-{uuid.uuid4().hex[:8]}"

    async def _seed():
        async with session_factory() as db:
            orgs = [Organization(id=oid, name=f"Org {i}", slug=f"slug-{i}-{uuid.uuid4().hex[:6]}") for i, oid in enumerate(org_ids)]
            db.add_all(orgs)
            await db.flush()

            user = User(
                id=user_id,
                email=f"perf2-{uuid.uuid4().hex[:6]}@example.com",
                name="Perf2 User",
                hashed_password="x",
                org_id=org_ids[0],
                role="admin",
            )
            db.add(user)
            await db.flush()

            for i, oid in enumerate(org_ids):
                db.add(OrgMembership(id=f"mem-{i}-{uuid.uuid4().hex[:6]}", user_id=user_id, org_id=oid, role="admin"))

            project = Project(id=project_id, name="Scale Project", owner_id=user_id, org_id=org_ids[0])
            db.add(project)
            await db.flush()

            # Create 8 TrainingRuns each with 2 ModelArtifacts and 6 RegisteredModels each with 2 versions
            for idx in range(8):
                run = TrainingRun(
                    id=f"run-{idx}-{uuid.uuid4().hex[:6]}",
                    project_id=project_id,
                    problem_type="classification",
                    target_column="y",
                    status="completed",
                    completed_at=utc_now(),
                )
                db.add(run)
                await db.flush()
                for m_i in range(2):
                    art = ModelArtifact(
                        id=f"art-{idx}-{m_i}-{uuid.uuid4().hex[:6]}",
                        training_run_id=run.id,
                        name=f"Model-{idx}-{m_i}",
                        algorithm="random_forest",
                        problem_type="classification",
                        framework="sklearn",
                        status="trained",
                    )
                    db.add(art)

            for idx in range(6):
                rm = RegisteredModel(
                    id=f"rm-{idx}-{uuid.uuid4().hex[:6]}",
                    project_id=project_id,
                    name=f"RegModel-{idx}",
                )
                db.add(rm)
                await db.flush()
                for v_num in (1, 2):
                    db.add(
                        ModelVersion(
                            id=f"mv-{idx}-{v_num}-{uuid.uuid4().hex[:6]}",
                            registered_model_id=rm.id,
                            project_id=project_id,
                            version=v_num,
                            stage="draft" if v_num == 1 else "staging",
                            algorithm="random_forest",
                            framework="sklearn",
                        )
                    )
            await db.commit()
            return user.email, org_ids[0]

    email, primary_org_id = asyncio.run(_seed())
    token = auth_service.create_access_token(user_id, email, primary_org_id, "admin")
    headers = {"Authorization": f"Bearer {token}"}

    # Project detail: even with 8 runs and 6 registered models, query count stays bounded (no 8 + 6 loop queries)
    proj_queries = _count_queries(
        database.engine,
        lambda: assert_ok(client.get(f"/api/v1/projects/{project_id}", headers=headers)),
    )
    assert proj_queries <= 14, f"Too many SELECT queries in get_project_detail (possible N+1): {proj_queries}"

    # Governance registry: 6 registered models x 2 versions must not do 6 extra queries
    reg_queries = _count_queries(
        database.engine,
        lambda: assert_ok(client.get(f"/api/v1/projects/{project_id}/registry", headers=headers)),
    )
    assert reg_queries <= 8, f"Too many SELECT queries in get_project_registry (possible N+1): {reg_queries}"

    # Auth /me and /orgs with 6 memberships must use single JOIN rather than 6 db.get loops
    me_queries = _count_queries(
        database.engine,
        lambda: assert_ok(client.get("/api/v1/auth/me", headers=headers)),
    )
    assert me_queries <= 6, f"Too many SELECT queries in /auth/me: {me_queries}"

    orgs_queries_1 = _count_queries(
        database.engine,
        lambda: assert_ok(client.get("/api/v1/auth/orgs", headers=headers)),
    )

    # Seed 5 additional orgs + memberships for the same user and verify SELECT count stays constant (no N+1)
    async def _seed_more_orgs():
        async with session_factory() as db:
            for j in range(10, 15):
                extra_org = Organization(id=f"org-extra-{j}-{uuid.uuid4().hex[:6]}", name=f"Extra {j}", slug=f"extra-{j}-{uuid.uuid4().hex[:6]}")
                db.add(extra_org)
                await db.flush()
                db.add(OrgMembership(id=f"mem-extra-{j}-{uuid.uuid4().hex[:6]}", user_id=user_id, org_id=extra_org.id, role="viewer"))
            await db.commit()

    asyncio.run(_seed_more_orgs())
    orgs_queries_after = _count_queries(
        database.engine,
        lambda: assert_ok(client.get("/api/v1/auth/orgs", headers=headers)),
    )
    assert orgs_queries_after == orgs_queries_1, f"Query count grew with N orgs ({orgs_queries_1} -> {orgs_queries_after})"
    assert orgs_queries_after <= 5, f"Unexpected query count in /auth/orgs: {orgs_queries_after}"


def assert_ok(resp):
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_perf02_hot_table_indexes_and_alembic_0007(isolated_env):
    async def _inspect_indexes():
        async with database.engine.begin() as conn:
            def _collect(sync_conn):
                insp = inspect(sync_conn)
                return {
                    tbl: {idx["name"] for idx in insp.get_indexes(tbl)}
                    for tbl in ("datasets", "training_runs", "deployments", "prediction_logs", "usage_ledgers")
                }

            return await conn.run_sync(_collect)

    idx_map = asyncio.run(_inspect_indexes())
    assert "ix_datasets_project_created" in idx_map["datasets"]
    assert "ix_training_runs_project_started" in idx_map["training_runs"]
    assert "ix_deployments_project_status_stage" in idx_map["deployments"]
    assert "ix_prediction_logs_dep_created" in idx_map["prediction_logs"]
    assert "ix_usage_ledgers_org_period_metric" in idx_map["usage_ledgers"]
