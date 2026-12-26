import asyncio
import pytest
from sqlalchemy import delete

from helpers import isolated_app_client
from models.orm_models import Dataset, TrainingRun
from routers import training as training_router
from services import data_service


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_be07_08_") as env:
        yield env


def test_be07_profile_readonly_preview_stage_deleted_wait_and_temp_suffixes(isolated_env, monkeypatch):
    """BE-07: GET /profile is read-only, preview honors stage, wait=True returns 404 if deleted, temp suffix allowlisted."""
    client, _, session_factory, _ = isolated_env
    proj = client.post("/api/v1/projects", json={"name": "BE07 Proj"}).json()
    pid = proj["id"]

    csv_bytes = b"x,y,label\n1,10,a\n2,20,b\n3,30,a\n4,40,b\n5,50,a\n6,60,b\n"
    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("data.csv", csv_bytes, "text/csv")},
    ).json()
    ds_id = up["id"]

    # 1. GET /profile MUST NOT mutate Dataset.profile_json / cache_key / StepCacheEntry
    get_prof = client.get(f"/api/v1/datasets/{ds_id}/profile")
    assert get_prof.status_code == 200
    assert get_prof.json()["rowCount"] == 6

    async def _check_unmutated():
        async with session_factory() as db:
            ds = await db.get(Dataset, ds_id)
            assert ds.profile_json is None
            assert ds.cache_key is None

    asyncio.run(_check_unmutated())

    # POST /profile computes and persists cleanly
    post_prof = client.post(f"/api/v1/datasets/{ds_id}/profile")
    assert post_prof.status_code == 200
    async def _check_persisted():
        async with session_factory() as db:
            ds = await db.get(Dataset, ds_id)
            assert ds.profile_json is not None

    asyncio.run(_check_persisted())

    # 2. Clean -> Preview honors `stage` parameter & rejects invalid stages with 422
    clean_res = client.post(
        f"/api/v1/datasets/{ds_id}/clean",
        json={"steps": [{"type": "drop_column", "column": "y", "params": {}}]},
    )
    assert clean_res.status_code == 200

    bad_stage = client.get(f"/api/v1/datasets/{ds_id}/preview?stage=bogus_stage")
    assert bad_stage.status_code == 422

    missing_stage = client.get(f"/api/v1/datasets/{ds_id}/preview?stage=features")
    assert missing_stage.status_code == 404

    clean_preview = client.get(f"/api/v1/datasets/{ds_id}/preview?stage=clean")
    assert clean_preview.status_code == 200
    assert clean_preview.json()["columns"] == ["x", "label"]

    # 3. Malicious upload temp suffixes rejected cleanly
    assert data_service._safe_temp_suffix("bad.csv/../../evil", "csv") == ".csv"
    with pytest.raises(ValueError):
        data_service._safe_temp_suffix("evil.exe", "unknown_fmt")

    # 4. Deleted training run during wait=True returns controlled 404 (not AttributeError / 500)
    async def _deleting_training_job(**kwargs):
        rid = kwargs["run_id"]
        async with session_factory() as db:
            await db.execute(delete(TrainingRun).where(TrainingRun.id == rid))
            await db.commit()

    monkeypatch.setattr(training_router, "_execute_training_job", _deleting_training_job)
    tr_del = client.post(
        f"/api/v1/training/{pid}/run?wait=true",
        json={"dataset_id": ds_id, "target_column": "label", "problem_type": "classification"},
    )
    assert tr_del.status_code == 404


def test_be08_canonical_and_legacy_dataset_stage_lineage(isolated_env):
    """BE-08: Canonical clean/features stages and legacy cleaned/engineered records both yield valid lineage DAG nodes & edges."""
    client, _, session_factory, _ = isolated_env
    proj = client.post("/api/v1/projects", json={"name": "BE08 Lineage"}).json()
    pid = proj["id"]

    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("raw.csv", b"a,b,y\n1,2,0\n3,4,1\n", "text/csv")},
    ).json()
    raw_id = up["id"]

    clean_id = client.post(
        f"/api/v1/datasets/{raw_id}/clean",
        json={"steps": [{"type": "drop_missing", "column": "a", "params": {}}]},
    ).json()["clean_dataset_id"]

    feat_id = client.post(
        f"/api/v1/datasets/{clean_id}/features",
        json={"steps": [{"op": "add", "sourceColumns": ["a", "b"], "outputColumn": "sum_ab"}]},
    ).json()["dataset_id"]

    lineage = client.get(f"/api/v1/projects/{pid}/lineage").json()
    nodes_by_id = {n["id"]: n for n in lineage["nodes"]}
    edge_set = {(e["source"], e["target"], e["label"]) for e in lineage["edges"]}

    assert nodes_by_id[f"dataset:{raw_id}"]["nodeType"] == "dataset_raw"
    assert nodes_by_id[f"dataset:{clean_id}"]["nodeType"] == "dataset_clean"
    assert nodes_by_id[f"dataset:{feat_id}"]["nodeType"] == "dataset_features"
    assert (f"dataset:{raw_id}", f"dataset:{clean_id}", "clean") in edge_set
    assert (f"dataset:{clean_id}", f"dataset:{feat_id}", "features") in edge_set

    # Verify legacy 'cleaned' / 'engineered' stage strings normalize identically on project reload
    async def _seed_legacy_stages():
        async with session_factory() as db:
            c = await db.get(Dataset, clean_id)
            f = await db.get(Dataset, feat_id)
            c.stage = "cleaned"
            f.stage = "engineered"
            await db.commit()

    asyncio.run(_seed_legacy_stages())
    lineage_legacy = client.get(f"/api/v1/projects/{pid}/lineage").json()
    legacy_nodes = {n["id"]: n for n in lineage_legacy["nodes"]}
    legacy_edges = {(e["source"], e["target"], e["label"]) for e in lineage_legacy["edges"]}
    assert legacy_nodes[f"dataset:{clean_id}"]["nodeType"] == "dataset_clean"
    assert legacy_nodes[f"dataset:{feat_id}"]["nodeType"] == "dataset_features"
    assert (f"dataset:{raw_id}", f"dataset:{clean_id}", "clean") in legacy_edges
    assert (f"dataset:{clean_id}", f"dataset:{feat_id}", "features") in legacy_edges
