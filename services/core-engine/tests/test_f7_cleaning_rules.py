import pathlib
import re

import pytest

from helpers import isolated_app_client
from services import data_service

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


@pytest.fixture()
def isolated_client(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_f7_") as (client, _, _, _):
        yield client


def test_backend_auto_clean_never_preselects_column_removal(isolated_client):
    client = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "F7 AutoClean Rules"}).json()["id"]

    # Dataset with: constant column ('const_col'), 90% missing column ('mostly_empty'),
    # numeric missing value ('num_col'), and duplicate row
    rows = ["const_col,mostly_empty,num_col,target"]
    for i in range(10):
        empty_v = "keep" if i == 0 else ""
        num_v = "" if i == 1 else str(10 + i)
        rows.append(f"same,{empty_v},{num_v},{i % 2}")
    rows.append("same,,10,0")  # duplicate of row 0 except empty_v; add exact dup of row 2:
    rows.append("same,,12,0")

    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("f7.csv", ("\n".join(rows) + "\n").encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]

    # Approve num_col & target as numeric cleanly
    client.post(
        f"/api/v1/datasets/{ds_id}/approve-types",
        json={
            "conversions": [
                {"column": "num_col", "target_type": "integer"},
                {"column": "target", "target_type": "integer"},
            ]
        },
    )
    typed_id = client.get(f"/api/v1/projects/{proj_id}").json()["datasets"][-1]["id"]

    res = client.get(f"/api/v1/datasets/{typed_id}/auto-clean-steps")
    assert res.status_code == 200, res.text
    steps = res.json()["steps"]
    drop_steps = [s for s in steps if s["type"] == "drop_column"]
    assert len(drop_steps) >= 2
    for ds in drop_steps:
        assert "preselected" in ds
        assert ds["preselected"] is False


def test_frontend_has_no_local_cleaning_rules_shows_offline_error_and_never_preselects_drop():
    store_src = (REPO_ROOT / "apps" / "web" / "src" / "lib" / "store.ts").read_text(encoding="utf-8")
    agent_src = (REPO_ROOT / "apps" / "web" / "src" / "lib" / "agent.ts").read_text(encoding="utf-8")
    refine_src = (REPO_ROOT / "apps" / "web" / "src" / "components" / "workspace" / "stages" / "RefineStage.tsx").read_text(encoding="utf-8")

    # 1. Frontend RefineStage must never preselect drop_column
    assert 'useState<CleaningStepType>("drop_column")' not in refine_src

    # 2. Store autoClean must never fall back to local heuristic rules when backend is offline
    auto_clean_block = store_src.split("autoClean: async", 1)[1].split("applyFeatureSteps:", 1)[0]
    assert "Local fallback" not in auto_clean_block
    assert 'type: "drop_column"' not in auto_clean_block
    assert "nullPct >" not in auto_clean_block
    assert "offline" in auto_clean_block.lower()

    # 3. Agent insights must not duplicate local cleaning rules or pre-build drop_column payloads
    assert 'type: "drop_column"' not in agent_src
    assert not re.search(r"nullPct\s*>\s*0\.(3|5|8)", agent_src)
