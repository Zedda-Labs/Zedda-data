import datetime as dt
import os
import pathlib
import sqlite3
import subprocess
import sys

import fakeredis
import pytest

from autosage import UnifiedClient
from helpers import approve_suggested_types, isolated_app_client, wait_for_training_run
from services import connector_service, feature_store_service


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_pc_") as env:
        feature_store_service.set_redis_client_override(None)
        feature_store_service.reset_local_cache()
        yield env
        feature_store_service.set_redis_client_override(None)
        feature_store_service.reset_local_cache()


def test_cross_db_federation_duckdb_attach_and_materialize(isolated_env, tmp_path):
    """Phase C: Live DuckDB ATTACH cross-DB joins across external SQLite DBs + Dataset, AST-safe & secret-redacted."""
    http_client, _, _, _ = isolated_env

    proj = http_client.post("/api/v1/projects", json={"name": "Cross-DB Federation"}).json()
    pid = proj["id"]

    # 1. Create two separate external SQLite databases simulating independent operational stores
    orders_db = tmp_path / "ext_orders_secret_path.db"
    c1 = sqlite3.connect(str(orders_db))
    c1.execute("CREATE TABLE orders (order_id INT, customer_id INT, amount DOUBLE)")
    c1.executemany(
        "INSERT INTO orders VALUES (?, ?, ?)",
        [(101, 1, 120.0), (102, 2, 45.0), (103, 3, 300.0)],
    )
    c1.commit()
    c1.close()

    scores_db = tmp_path / "ext_scores.db"
    c2 = sqlite3.connect(str(scores_db))
    c2.execute("CREATE TABLE risk_scores (customer_id INT, loyalty_score INT, region TEXT)")
    c2.executemany(
        "INSERT INTO risk_scores VALUES (?, ?, ?)",
        [(1, 10, "us-east"), (2, 5, "eu-west"), (3, 12, "us-west")],
    )
    c2.commit()
    c2.close()

    # 2. Upload a CSV Dataset inside the project
    cust_csv = "customer_id,tier,churn\n1,pro,0\n2,free,1\n3,pro,0\n"
    cust_ds = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("customers.csv", cust_csv.encode("utf-8"), "text/csv")},
    ).json()
    cust_typed_id = approve_suggested_types(http_client, cust_ds["id"])

    # Register both external SQLite connectors
    conn_orders = http_client.post(
        f"/api/v1/projects/{pid}/connectors",
        json={"name": "OrdersSQLite", "connector_type": "sqlite", "config": {"path": str(orders_db)}},
    )
    assert conn_orders.status_code == 200, conn_orders.text
    cid_orders = conn_orders.json()["connection"]["id"]

    conn_scores = http_client.post(
        f"/api/v1/projects/{pid}/connectors",
        json={"name": "ScoresSQLite", "connector_type": "sqlite", "config": {"path": str(scores_db)}},
    )
    assert conn_scores.status_code == 200, conn_scores.text
    cid_scores = conn_scores.json()["connection"]["id"]

    # Check federation source discovery lists both Datasets & Connections
    sources = http_client.get(f"/api/v1/projects/{pid}/federation/sources")
    assert sources.status_code == 200, sources.text
    assert any(d["id"] == cust_typed_id for d in sources.json()["datasets"])
    assert len(sources.json()["connections"]) == 2

    # 3. Live 3-way Cross-DB federated dry-run preview (CSV Dataset + Orders SQLite + Scores SQLite)
    fed_payload = {
        "project_id": pid,
        "nodes": [
            {"source_type": "dataset", "dataset_id": cust_typed_id, "alias": "cust"},
            {"source_type": "connection", "connection_id": cid_orders, "table_name": "orders", "alias": "ord"},
            {"source_type": "connection", "connection_id": cid_scores, "table_name": "risk_scores", "alias": "scr"},
        ],
        "edges": [
            {"left_alias": "cust", "left_key": "customer_id", "right_alias": "ord", "right_key": "customer_id", "join_type": "inner"},
            {"left_alias": "cust", "left_key": "customer_id", "right_alias": "scr", "right_key": "customer_id", "join_type": "inner"},
        ],
        "filters": [{"alias": "cust", "column": "tier", "op": "eq", "value": "pro"}],
        "computed_columns": [{"name": "spend_per_loyalty", "expression": "ROUND(ord.amount / NULLIF(scr.loyalty_score, 0), 2)"}],
        "dry_run": True,
        "preview_limit": 20,
    }
    res = http_client.post("/api/v1/federation/query", json=fed_payload)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["dry_run"] is True
    assert body["row_count"] == 2
    assert body["execution_modes"]["cust"] == "parquet_dataset"
    assert body["execution_modes"]["ord"] in ("duckdb_attach", "arrow_fallback")
    assert body["execution_modes"]["scr"] in ("duckdb_attach", "arrow_fallback")
    assert "ext_orders_secret_path.db" not in body["sql"]

    by_cid = {r["customer_id"]: r for r in body["rows"]}
    assert by_cid[1]["spend_per_loyalty"] == 12.0
    assert by_cid[3]["spend_per_loyalty"] == 25.0
    assert by_cid[3]["region"] == "us-west"

    # 4. Dangerous SQL AST constructs MUST be rejected cleanly with HTTP 400
    for evil_expr in ("DROP TABLE ord", "read_csv('/etc/passwd')", "1; ATTACH '/tmp/evil.db' AS x"):
        bad = http_client.post(
            "/api/v1/federation/query",
            json={**fed_payload, "computed_columns": [{"name": "bad_col", "expression": evil_expr}]},
        )
        assert bad.status_code == 400, f"Evil expr '{evil_expr}' expected 400, got {bad.status_code}"

    # 5. Materialize federated cross-DB join into a Project Parquet Dataset
    mat = http_client.post(
        "/api/v1/federation/query",
        json={**fed_payload, "filters": [], "dry_run": False, "output_name": "federated_customer_360"},
    )
    assert mat.status_code == 200, mat.text
    mdata = mat.json()
    assert mdata["dry_run"] is False
    assert mdata["dataset"]["stage"] == "joined"
    assert mdata["dataset"]["row_count"] == 3


def test_mongodb_connector_flatten_security_and_federated_join(isolated_env, monkeypatch):
    """Phase C: MongoDB connector tests ping/list/flatten nested BSON, blocks $where JS, and joins in DuckDB."""
    http_client, _, _, _ = isolated_env

    sample_docs = [
        {
            "_id": "mongo_obj_1",
            "customer_id": 1,
            "plan": "enterprise",
            "profile": {"city": "Austin", "tenure_months": 18},
            "updated_at": dt.datetime(2026, 12, 1, 10, 0, 0),
        },
        {
            "_id": "mongo_obj_2",
            "customer_id": 2,
            "plan": "starter",
            "profile": {"city": "Berlin", "tenure_months": 4},
            "updated_at": dt.datetime(2026, 12, 2, 12, 0, 0),
        },
    ]

    class _FakeCursor:
        def __init__(self, docs, filt):
            self._docs = [
                d for d in docs
                if all(d.get(k) == v for k, v in (filt or {}).items())
            ]
            self._limit = None

        def limit(self, n):
            self._limit = n
            return self

        def __iter__(self):
            return iter(self._docs[: self._limit] if self._limit else self._docs)

    class _FakeCollection:
        def find(self, filt=None):
            return _FakeCursor(sample_docs, filt)

    class _FakeAdmin:
        def command(self, name):
            assert name == "ping"
            return {"ok": 1}

    class _FakeDb:
        def list_collection_names(self):
            return ["events", "customer_profiles", "system.indexes"]

        def __getitem__(self, name):
            assert name in ("customer_profiles", "events")
            return _FakeCollection()

    class _FakeMongoClient:
        admin = _FakeAdmin()

        def close(self):
            pass

    import socket
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 27017))],
    )
    monkeypatch.setattr(connector_service, "_connect_mongo", lambda cfg: (_FakeMongoClient(), _FakeDb()))

    proj = http_client.post("/api/v1/projects", json={"name": "Mongo Federation"}).json()
    pid = proj["id"]

    conn_res = http_client.post(
        f"/api/v1/projects/{pid}/connectors",
        json={
            "name": "ProdMongo",
            "connector_type": "mongodb",
            "config": {"uri": "mongodb://user:pass@mongo.example.com:27017/crm"},
        },
    )
    assert conn_res.status_code == 200, conn_res.text
    cid = conn_res.json()["connection"]["id"]

    tbls = http_client.get(f"/api/v1/connectors/{cid}/tables").json()["tables"]
    assert tbls == ["customer_profiles", "events"]

    prev = http_client.post(
        f"/api/v1/connectors/{cid}/preview",
        json={"sql_or_table": "customer_profiles", "limit": 10},
    )
    assert prev.status_code == 200, prev.text
    assert "profile_city" in prev.json()["columns"]
    assert prev.json()["rows"][0]["profile_city"] == "Austin"

    # Reject dangerous $where / $function NoSQL JS injection
    bad_mongo = http_client.post(
        f"/api/v1/connectors/{cid}/preview",
        json={"sql_or_table": '{"collection": "customer_profiles", "filter": {"$where": "sleep(5000)"}}'},
    )
    assert bad_mongo.status_code == 400

    # Federate MongoDB collection with uploaded CSV dataset
    ds_csv = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("churn.csv", b"customer_id,churn\n1,0\n2,1\n", "text/csv")},
    ).json()

    fed = http_client.post(
        "/api/v1/federation/query",
        json={
            "project_id": pid,
            "nodes": [
                {"source_type": "dataset", "dataset_id": ds_csv["id"], "alias": "ds"},
                {"source_type": "connection", "connection_id": cid, "table_name": "customer_profiles", "alias": "m"},
            ],
            "edges": [
                {"left_alias": "ds", "left_key": "customer_id", "right_alias": "m", "right_key": "customer_id", "join_type": "inner"}
            ],
            "dry_run": True,
        },
    )
    assert fed.status_code == 200, fed.text
    fdata = fed.json()
    assert fdata["execution_modes"]["m"] == "mongo_arrow_federated"
    assert fdata["row_count"] == 2
    assert {r["profile_city"] for r in fdata["rows"]} == {"Austin", "Berlin"}


def test_redis_online_feature_store_sub5ms_and_inference_hydration(isolated_env):
    """Phase C: Redis Hash feature sync (<5ms lookup), deployment binding, entity_id hydration & fallback."""
    http_client, _, _, _ = isolated_env
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    feature_store_service.set_redis_client_override(fake_redis)

    proj = http_client.post("/api/v1/projects", json={"name": "Redis Feature Cache"}).json()
    pid = proj["id"]

    # Build entity-keyed training & serving dataset
    lines = ["customer_id,x1,x2,label"]
    for i in range(40):
        cid = f"cust_{i}"
        x1 = float(i % 10)
        x2 = float((i * 2) % 8)
        label = "high" if (x1 + x2) > 8.5 else "low"
        lines.append(f"{cid},{x1},{x2},{label}")

    ds = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("entities.csv", ("\n".join(lines) + "\n").encode("utf-8"), "text/csv")},
    ).json()
    did = approve_suggested_types(http_client, ds["id"])

    tr = http_client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": did,
            "target_column": "label",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": False,
        },
    )
    assert tr.status_code == 202, tr.text
    run_data = wait_for_training_run(http_client, tr.json()["id"])
    best = next(m for m in run_data["models"] if m["is_best"])

    dep = http_client.post(
        f"/api/v1/projects/{pid}/deploy",
        json={"model_artifact_id": best["id"], "stage": "production"},
    ).json()
    dep_id = dep["id"]
    dep_key = dep["api_key"]

    # 1. Materialize feature view into Redis Hashes
    fv_res = http_client.post(
        f"/api/v1/projects/{pid}/feature-views",
        json={
            "name": "customer_realtime_v1",
            "dataset_id": did,
            "entity_key": "customer_id",
            "feature_columns": ["x1", "x2"],
            "ttl_seconds": 3600,
        },
    )
    assert fv_res.status_code == 200, fv_res.text
    fv_body = fv_res.json()
    fv_id = fv_body["featureView"]["id"]
    assert fv_body["sync"]["backend"] == "redis"
    assert fv_body["sync"]["synced_rows"] == 40
    assert fake_redis.ttl(f"fs:v1:{fv_id}:cust_9") > 0

    # 2. Sub-5ms point lookup preserves exact float/numeric schema
    lk = http_client.get(f"/api/v1/feature-views/{fv_id}/entities/cust_9")
    assert lk.status_code == 200, lk.text
    lk_data = lk.json()
    assert lk_data["cache_hit"] is True
    assert lk_data["backend"] == "redis"
    assert lk_data["lookup_latency_ms"] < 5.0
    assert lk_data["features"] == {"x1": 9.0, "x2": 2.0}

    # 3. Bind feature view to deployment -> predict using ONLY entity_id
    bind = http_client.patch(
        f"/api/v1/deployments/{dep_id}/feature-view",
        json={"feature_view_id": fv_id},
    )
    assert bind.status_code == 200, bind.text

    hydrated_pred = http_client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {dep_key}"},
        json={"entity_id": "cust_9", "features": {}},
    )
    assert hydrated_pred.status_code == 200, hydrated_pred.text
    hp = hydrated_pred.json()
    assert hp["feature_cache_hit"] is True
    assert hp["hydrated_features_count"] >= 2
    assert hp["feature_backend"] == "redis"
    assert hp["feature_lookup_ms"] < 5.0

    # Explicit partial override merges on top of cached features cleanly
    override_pred = http_client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {dep_key}"},
        json={"entity_id": "cust_9", "features": {"x1": 9.0, "x2": 7.0}},
    )
    assert override_pred.status_code == 200
    assert override_pred.json()["prediction"] == "high"
    assert override_pred.json()["hydrated_features_count"] == 0

    # Unknown entity_id without features fails cleanly with 404 (never silent zeros)
    miss = http_client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {dep_key}"},
        json={"entity_id": "cust_unknown_999", "features": {}},
    )
    assert miss.status_code == 404

    # SDK predict(entity_id=...) and lookup_features(...)
    with UnifiedClient(base_url="http://testserver", api_key=dep_key, project_id=pid, http_client=http_client) as ai:
        sdk_lk = ai.lookup_features(fv_id, "cust_0")
        assert sdk_lk["features"] == {"x1": 0.0, "x2": 0.0}
        sdk_pred = ai.predict(deployment_id=dep_id, entity_id="cust_9")
        assert sdk_pred.feature_cache_hit is True
        assert sdk_pred.prediction in ("high", "low")

        # Raw non-entity prediction still behaves identically
        raw_pred = ai.predict({"customer_id": "cust_0", "x1": 9.0, "x2": 7.0}, deployment_id=dep_id)
        assert raw_pred.feature_cache_hit is None
        assert raw_pred.hydrated_features_count == 0

    # 4. Local in-memory fallback works cleanly when Redis is disabled/offline
    feature_store_service.set_redis_client_override(None)
    feature_store_service.reset_local_cache()
    from config import settings

    old_redis_url = settings.REDIS_URL
    settings.REDIS_URL = ""
    try:
        resync = http_client.post(f"/api/v1/feature-views/{fv_id}/sync")
        assert resync.status_code == 200, resync.text
        assert resync.json()["sync"]["backend"] == "memory_fallback"

        mem_pred = http_client.post(
            f"/api/v1/predict/{dep_id}",
            headers={"Authorization": f"Bearer {dep_key}"},
            json={"entity_id": "cust_9"},
        )
        assert mem_pred.status_code == 200
        assert mem_pred.json()["feature_cache_hit"] is True
        assert mem_pred.json()["feature_backend"] == "memory_fallback"
    finally:
        settings.REDIS_URL = old_redis_url


def test_alembic_upgrade_head_0003(tmp_path):
    """Phase C: Alembic migrations 0001 -> 0002 -> 0003 apply cleanly and support downgrade."""
    db_file = tmp_path / "alembic_test_0003.db"
    core_dir = pathlib.Path(__file__).resolve().parents[1]
    run_env = os.environ.copy()
    run_env["DATABASE_URL"] = f"sqlite+aiosqlite:///{db_file}"

    proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(core_dir),
        env=run_env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Alembic upgrade failed:\n{proc.stdout}\n{proc.stderr}"

    conn = sqlite3.connect(str(db_file))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "online_feature_views" in tables
    dep_cols = {r[1] for r in conn.execute("PRAGMA table_info(deployments)").fetchall()}
    assert {"feature_view_id", "entity_key_column"}.issubset(dep_cols)
    conn.close()


def test_federation_dsn_encoding_internal_db_guard_and_row_limits(isolated_env, tmp_path):
    """Verify special-char DSN credential escaping, internal SQLite DB attach blocking, and ATTACH row limits."""
    from services import federation_service

    http_client, _, _, _ = isolated_env

    # 1. Special characters (@, #, :) in passwords are encoded cleanly without breaking ATTACH URIs
    pg_struct = federation_service._build_attach_dsn(
        "postgres",
        {"host": "pg.internal", "port": 5432, "database": "prod_db", "username": "svc_user", "password": "P@ss#1:2/3"},
    )
    assert pg_struct == "postgresql://svc_user:P%40ss%231%3A2%2F3@pg.internal:5432/prod_db"

    pg_uri = federation_service._build_attach_dsn(
        "postgres",
        {"uri": "postgresql://admin:S3cr@t#9@db.host:5432/analytics?sslmode=require"},
    )
    assert pg_uri == "postgresql://admin:S3cr%40t%239@db.host:5432/analytics?sslmode=require"

    my_kv = federation_service._build_attach_dsn(
        "mysql",
        {"host": "my.internal", "port": 3306, "database": "erp", "username": "bi", "password": "pa'ss word"},
    )
    assert "password='pa\\'ss word'" in my_kv

    # 2. Internal active SQLite metadata DB cannot be registered as a connector or attached via federation
    internal_db = federation_service._active_sqlite_db_path()
    assert internal_db is not None
    proj = http_client.post("/api/v1/projects", json={"name": "Security & Limits"}).json()
    pid = proj["id"]

    blocked_conn = http_client.post(
        f"/api/v1/projects/{pid}/connectors",
        json={"name": "SelfDB", "connector_type": "sqlite", "config": {"path": str(internal_db)}},
    )
    assert blocked_conn.status_code == 400
    assert "internal" in blocked_conn.text.lower()

    with pytest.raises(ValueError, match="internal"):
        federation_service._guard_sqlite_internal_db(str(internal_db))

    # 3. Verify source_row_limit wraps native DuckDB ATTACH relation consistently
    big_db = tmp_path / "five_rows.db"
    c = sqlite3.connect(str(big_db))
    c.execute("CREATE TABLE events (id INT, val DOUBLE)")
    c.executemany("INSERT INTO events VALUES (?, ?)", [(i, float(i * 10)) for i in range(1, 15)])
    c.commit()
    c.close()

    conn_big = http_client.post(
        f"/api/v1/projects/{pid}/connectors",
        json={"name": "BigSQLite", "connector_type": "sqlite", "config": {"path": str(big_db)}},
    ).json()["connection"]["id"]

    bounded = http_client.post(
        "/api/v1/federation/query",
        json={
            "project_id": pid,
            "nodes": [{"source_type": "connection", "connection_id": conn_big, "table_name": "events", "alias": "e"}],
            "dry_run": True,
            "preview_limit": 100,
            "source_row_limit": 10,
        },
    )
    assert bounded.status_code == 200, bounded.text
    assert bounded.json()["row_count"] == 10


def test_project_delete_purges_feature_store_keys(isolated_env):
    """Verify deleting a project removes OnlineFeatureView ORM rows and purges Redis/memory cache."""
    http_client, _, _, _ = isolated_env
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    feature_store_service.set_redis_client_override(fake_redis)

    proj = http_client.post("/api/v1/projects", json={"name": "Delete Purge Project"}).json()
    pid = proj["id"]
    ds = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("entities.csv", b"cid,score\n1,42.5\n2,84.0\n", "text/csv")},
    ).json()

    fv = http_client.post(
        f"/api/v1/projects/{pid}/feature-views",
        json={"name": "purge_fv", "dataset_id": ds["id"], "entity_key": "cid"},
    )
    assert fv.status_code == 200, fv.text
    fv_id = fv.json()["featureView"]["id"]
    assert feature_store_service.get_entity_features(fv_id, "1")["cache_hit"] is True
    assert len(fake_redis.keys(f"fs:v1:{fv_id}:*")) == 2

    deleted = http_client.delete(f"/api/v1/projects/{pid}")
    assert deleted.status_code == 200, deleted.text
    assert feature_store_service.get_entity_features(fv_id, "1")["cache_hit"] is False
    assert fake_redis.keys(f"fs:v1:{fv_id}:*") == []
