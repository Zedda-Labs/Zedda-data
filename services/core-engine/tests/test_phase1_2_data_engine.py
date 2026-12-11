import asyncio
import pathlib
import shutil
import tempfile

import polars as pl
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def isolated_client(monkeypatch):
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="autosage_p12_"))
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
            yield client
    finally:
        asyncio.run(test_engine.dispose())
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_profile_histograms_correlations_datetimes_and_dup_cols(isolated_client):
    client = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "DataEngineTest"}).json()["id"]

    # CSV with: duplicate space-normalized header, exact duplicate column,
    # datetime strings (unsorted), integer categorical, and float with missing value
    csv_lines = [
        "event_date,score ,score_,segment,revenue,dup_revenue",
        "2024-03-01,10,1,A,100.0,100.0",
        "2024-01-01,20,2,B,200.0,200.0",
        "2024-02-01,30,3,A,,",
        "2024-04-01,40,4,B,400.0,400.0",
        "2024-05-01,50,5,C,500.0,500.0",
        "2024-06-01,60,6,A,600.0,600.0",
    ]
    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("events.csv", "\n".join(csv_lines).encode(), "text/csv")},
    )
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]

    prof_res = client.post(f"/api/v1/datasets/{ds_id}/profile")
    assert prof_res.status_code == 200, prof_res.text
    prof = prof_res.json()

    assert prof["duplicateColumnCount"] >= 1
    assert "event_date" in prof["detectedDateTimeColumns"]

    cols_by_name = {c["name"]: c for c in prof["columns"]}
    assert cols_by_name["score"]["isPrimaryKey"] is False
    assert "histogram" in cols_by_name["revenue"]
    assert sum(cols_by_name["revenue"]["histogram"]["counts"]) == 5  # 5 non-null rows
    assert "topValues" in cols_by_name["score_"]

    # Verify unsorted CSV returns strictly chronological time-series
    ts_res = client.get(
        f"/api/v1/datasets/{ds_id}/time-series",
        params={"date_column": "event_date", "value_column": "score"},
    )
    assert ts_res.status_code == 200, ts_res.text
    ts = ts_res.json()
    assert ts["values"][0] == 20.0  # 2024-01-01 comes first, not 10.0!
    assert ts["dates"] == sorted(ts["dates"])

    # Correlation between score and revenue should be ~1.0 (not pulled to 0 by null fill)
    score_rev_corr = [
        c for c in prof["correlations"]
        if {c["x"], c["y"]} == {"score", "revenue"}
    ]
    assert score_rev_corr and score_rev_corr[0]["value"] > 0.99


def test_cleaning_and_feature_engineering_ops(isolated_client):
    client = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "CleanFeatTest"}).json()["id"]

    csv_lines = [
        "ts,amount,units,cat,str_num",
        "2024-01-01,100.0,2,x,10",
        "2024-01-02,,4,y,20",
        "2024-01-03,300.0,6,x,30",
        "2024-01-04,400.0,8,z,40",
        "2024-01-05,500.0,10,y,50",
    ]
    ds_id = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("clean_feat.csv", "\n".join(csv_lines).encode(), "text/csv")},
    ).json()["id"]

    clean_res = client.post(
        f"/api/v1/datasets/{ds_id}/clean",
        json={
            "steps": [
                {"type": "fill_missing", "column": "amount", "params": {"strategy": "ffill"}},
                {"type": "convert_type", "column": "str_num", "params": {"new_type": "float"}},
                {"type": "parse_datetime", "column": "ts", "params": {}},
                {"type": "encode_categorical", "column": "cat", "params": {"method": "label"}},
                {"type": "scale_numeric", "column": "str_num", "params": {"method": "minmax"}},
            ]
        },
    )
    assert clean_res.status_code == 200, clean_res.text
    clean_body = clean_res.json()
    assert clean_body["profile"]["totalNullCells"] == 0
    clean_id = clean_body["clean_dataset_id"]

    # Check feature engineering on cleaned dataset
    feat_res = client.post(
        f"/api/v1/datasets/{clean_id}/features",
        json={
            "steps": [
                {"op": "extract_date_parts", "sourceColumns": ["ts"], "outputColumn": "ts", "params": {}},
                {"op": "log_transform", "sourceColumns": ["amount"], "outputColumn": "amount_log", "params": {}},
                {"op": "interaction", "sourceColumns": ["amount", "units"], "outputColumn": "amount_x_units", "params": {}},
                {"op": "bin_numeric", "sourceColumns": ["units"], "outputColumn": "units_bin", "params": {"n_bins": 3}},
            ]
        },
    )
    assert feat_res.status_code == 200, feat_res.text
    feat_body = feat_res.json()
    assert feat_body["after_col_count"] > feat_body["before_col_count"]
    feat_cols = {c["name"] for c in feat_body["profile"]["columns"]}
    assert {"ts_year", "ts_month", "amount_log", "amount_x_units", "units_bin"}.issubset(feat_cols)
