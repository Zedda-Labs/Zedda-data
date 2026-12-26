"""Regression tests for PERF-03: bounded LRU/TTL feature store, zero-copy duplicate detection, single-pass ZIP, O(N) lineage."""

from __future__ import annotations

import asyncio
import time
import uuid

import polars as pl
import pytest

from helpers import isolated_app_client
from models.orm_models import Organization, PipelineRun, PipelineStepRun, Project
from services import cv_service, data_service, feature_store_service, lineage_service, upload_security


def test_perf03_feature_store_lru_bounds_and_ttl_sweep(monkeypatch):
    feature_store_service.reset_local_cache()
    monkeypatch.setattr(feature_store_service, "_get_redis_client", lambda: None)
    monkeypatch.setattr(feature_store_service, "_FS_MEMORY_MAX_VIEWS", 4)
    monkeypatch.setattr(feature_store_service, "_FS_MEMORY_MAX_ENTITIES_PER_VIEW", 5)

    try:
        df = pl.DataFrame({"id": [f"e{i}" for i in range(10)], "f": list(range(10))})
        for idx in range(7):
            res = feature_store_service.sync_dataframe_to_feature_store(
                f"view-{idx}",
                df,
                entity_key="id",
                ttl_seconds=60,
            )
            # Bounded entities per view
            assert res["synced_rows"] == 5

        # Bounded views (LRU kept last 4)
        assert len(feature_store_service._MEMORY_STORE) == 4
        assert "view-0" not in feature_store_service._MEMORY_STORE
        assert "view-6" in feature_store_service._MEMORY_STORE

        # TTL sweep removes expired views cleanly
        expired_df = pl.DataFrame({"id": ["x1"], "f": [1.0]})
        feature_store_service.sync_dataframe_to_feature_store(
            "view-exp", expired_df, entity_key="id", ttl_seconds=0
        )
        # Force monotonic advance check via negative expiration manually on one view
        with feature_store_service._MEMORY_LOCK:
            feature_store_service._MEMORY_STORE["view-exp"]["x1"] = (time.monotonic() - 10.0, {"f": 1.0})
            feature_store_service._sweep_expired_memory_locked(time.monotonic(), force=True)
            assert "view-exp" not in feature_store_service._MEMORY_STORE
    finally:
        feature_store_service.reset_local_cache()


def test_perf03_profile_duplicate_columns_without_to_list(monkeypatch):
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, None, 5],
            "b": [1, 2, 3, None, 5],  # exact duplicate of a
            "c": [1, 2, 3, 4, 5],     # same non-null overlap, differs at index 3
            "d": ["x", "y", "z", "x", "y"],
            "e": ["x", "y", "z", "x", "y"],  # exact duplicate of d
        }
    )

    orig_to_list = pl.Series.to_list
    to_list_calls = []

    def _tracked_to_list(self, *args, **kwargs):
        to_list_calls.append(self.name)
        return orig_to_list(self, *args, **kwargs)

    # Ensure duplicate detection doesn't copy full columns into Python lists via to_list()
    # (_safe_sample slices .head(5) first, so only full-length calls matter)
    def _fail_large_to_list(self, *args, **kwargs):
        if len(self) > 10:
            raise AssertionError(f"Unexpected full-column to_list() on {self.name} (len={len(self)})")
        return orig_to_list(self, *args, **kwargs)

    big_df = pl.DataFrame(
        {
            "a": list(range(200)),
            "b": list(range(200)),
            "c": list(range(200, 400)),
        }
    )
    monkeypatch.setattr(pl.Series, "to_list", _fail_large_to_list)
    prof = data_service.profile_dataframe(big_df)
    assert prof["duplicateColumnCount"] == 1

    # Restore and verify small exact edge case with nulls
    monkeypatch.setattr(pl.Series, "to_list", orig_to_list)
    small_prof = data_service.profile_dataframe(df)
    assert small_prof["duplicateColumnCount"] == 2


def test_perf03_profile_vision_zip_parses_zip_single_pass(monkeypatch):
    zip_bytes = cv_service.generate_synthetic_vision_zip(samples_per_class=4, image_size=32)

    parse_calls = 0
    orig_safe_iter = upload_security.safe_iter_zip_entries

    def _counting_iter(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_safe_iter(*args, **kwargs)

    monkeypatch.setattr(upload_security, "safe_iter_zip_entries", _counting_iter)
    prof = cv_service.profile_vision_zip(zip_bytes)
    assert prof["taskType"] == "classification"
    assert prof["totalImages"] == 12
    assert parse_calls == 1, f"Expected single-pass ZIP inspection, got {parse_calls} parses"


def test_perf03_lineage_step_edges_accurate_and_fast(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_perf03_lin_") as env:
        _, _, session_factory, _ = env
        org_id = f"org-{uuid.uuid4().hex[:6]}"
        proj_id = f"proj-{uuid.uuid4().hex[:6]}"
        pr_id = f"pr-{uuid.uuid4().hex[:6]}"

        async def _seed_and_build():
            async with session_factory() as db:
                db.add(Organization(id=org_id, name="Lin Org", slug=org_id))
                await db.flush()
                db.add(Project(id=proj_id, name="Lin Proj", org_id=org_id))
                await db.flush()
                db.add(PipelineRun(id=pr_id, project_id=proj_id, name="p", status="completed"))
                await db.flush()

                prev_id = None
                for idx in range(250):
                    sid = f"step-{idx}"
                    db.add(
                        PipelineStepRun(
                            id=sid,
                            pipeline_run_id=pr_id,
                            project_id=proj_id,
                            step_name=f"s_{idx}",
                            execution_order=idx,
                            status="completed",
                            upstream_step_ids_json=[prev_id] if prev_id else [],
                        )
                    )
                    prev_id = sid
                await db.commit()

                res = await lineage_service.build_project_lineage(db, proj_id)
                return res

        res = asyncio.run(_seed_and_build())
        dep_edges = [e for e in res["edges"] if e["label"] == "depends_on"]
        assert len(dep_edges) == 249
