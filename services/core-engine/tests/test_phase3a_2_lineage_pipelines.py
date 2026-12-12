import io
from typing import Any, Dict, List

import httpx
import pytest

from autosage import AutoSageClient, pipeline, step
from helpers import isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p3a2_") as env:
        yield env


def _orders_csv() -> bytes:
    lines = ["order_id,cust_id,amount,qty,target"]
    for i in range(40):
        cust_id = (i % 5) + 1
        amount = float((i % 10) * 15 + 10)
        qty = (i % 4) + 1
        target = "1" if amount * qty > 120 else "0"
        lines.append(f"{i+1},{cust_id},{amount},{qty},{target}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _customers_csv() -> bytes:
    lines = ["cust_id,tier_score"]
    for cid in range(1, 6):
        lines.append(f"{cid},{cid * 10}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_full_lineage_dag_and_sdk_pipeline_step_caching(isolated_env):
    client, _, _, _ = isolated_env

    # 1. Project + two uploaded CSVs (orders + customers)
    proj = client.post("/api/v1/projects", json={"name": "Lineage & Pipelines"}).json()
    pid = proj["id"]

    up_orders = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("orders.csv", _orders_csv(), "text/csv")},
    )
    assert up_orders.status_code == 200
    orders_id = up_orders.json()["id"]

    up_cust = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("customers.csv", _customers_csv(), "text/csv")},
    )
    assert up_cust.status_code == 200
    cust_id = up_cust.json()["id"]

    # 2. Clean -> Engineer features -> Join
    c_res = client.post(
        f"/api/v1/datasets/{orders_id}/clean",
        json={"steps": [{"type": "drop_column", "column": "order_id", "params": {}}]},
    )
    assert c_res.status_code == 200, c_res.text
    clean_id = c_res.json()["clean_dataset_id"]

    f_res = client.post(
        f"/api/v1/datasets/{clean_id}/features",
        json={"steps": [{"op": "multiply", "sourceColumns": ["amount", "qty"], "outputColumn": "gross"}]},
    )
    assert f_res.status_code == 200, f_res.text
    feat_id = f_res.json()["dataset_id"]

    j_res = client.post(
        f"/api/v1/projects/{pid}/datasets/join",
        json={
            "left_dataset_id": feat_id,
            "right_dataset_id": cust_id,
            "left_key": "cust_id",
            "right_key": "cust_id",
            "join_type": "left",
            "output_name": "orders_enriched",
        },
    )
    assert j_res.status_code == 200, j_res.text
    joined_id = j_res.json()["dataset"]["id"]

    # 3. Train -> Register -> Approve -> Promote -> Deploy
    tr = client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": joined_id,
            "target_column": "target",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": False,
        },
    )
    assert tr.status_code == 202, tr.text
    run_data = wait_for_training_run(client, tr.json()["id"])
    assert run_data["status"] == "completed"
    best_model = next(m for m in run_data["models"] if m.get("is_best"))

    reg = client.post(
        f"/api/v1/projects/{pid}/registry/register",
        json={
            "model_artifact_id": best_model["id"],
            "registered_model_name": "order-risk",
            "initial_stage": "staging",
            "actor": "ml-engineer",
        },
    )
    assert reg.status_code == 200, reg.text
    ver_id = reg.json()["version"]["id"]

    app_res = client.post(
        f"/api/v1/registry/versions/{ver_id}/approve",
        json={"approved": True, "actor": "qa-lead", "notes": "Verified"},
    )
    assert app_res.status_code == 200, app_res.text

    prom = client.post(
        f"/api/v1/registry/versions/{ver_id}/promote",
        json={
            "target_stage": "production",
            "actor": "release-bot",
            "force": True,
            "reason": "Lineage test release",
        },
    )
    assert prom.status_code == 200, prom.text
    dep_id = prom.json()["deployment"]["id"]

    # 4. Run ZenML-style @pipeline with @step incremental caching via Python SDK
    class _TestTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            headers = dict(request.headers)
            res = client.request(
                method=request.method,
                url=str(request.url.raw_path.decode("ascii")),
                content=request.content,
                headers=headers,
            )
            return httpx.Response(status_code=res.status_code, content=res.content, headers=dict(res.headers))

    calls = {"extract": 0, "transform": 0, "score": 0}

    @step(cache=True)
    def extract_stats(dataset_id: str, multiplier: int = 2) -> Dict[str, Any]:
        calls["extract"] += 1
        return {"dataset_id": dataset_id, "values": [1 * multiplier, 2 * multiplier, 3 * multiplier]}

    @step(cache=True)
    def transform_stats(payload: Dict[str, Any], offset: int = 1) -> Dict[str, Any]:
        calls["transform"] += 1
        vals = [v + offset for v in payload["values"]]
        return {"values": vals}

    @step(cache=True)
    def compute_score(transformed: Dict[str, Any]) -> Dict[str, Any]:
        calls["score"] += 1
        return {"total": sum(transformed["values"]), "deployment_id": dep_id}

    @pipeline(name="order_feature_check", cache=True)
    def order_pipeline(dataset_id: str, multiplier: int = 2, offset: int = 1):
        raw = extract_stats(dataset_id=dataset_id, multiplier=multiplier)
        tr_out = transform_stats(payload=raw, offset=offset)
        return compute_score(transformed=tr_out)

    sdk = AutoSageClient(base_url="http://testserver", project_id=pid)
    sdk._client = httpx.Client(base_url="http://testserver", transport=_TestTransport())

    try:
        # Run 1: cold miss across all 3 steps
        exec1 = sdk.run_pipeline(order_pipeline, dataset_id=joined_id, multiplier=2, offset=1)
        assert exec1.status == "completed"
        assert exec1.output["total"] == (2 + 1) + (4 + 1) + (6 + 1)
        assert calls == {"extract": 1, "transform": 1, "score": 1}
        assert [s.cache_hit for s in exec1.steps] == [False, False, False]

        # Run 2: identical inputs -> 100% cache hit, zero step executions
        exec2 = sdk.run_pipeline(order_pipeline, dataset_id=joined_id, multiplier=2, offset=1)
        assert exec2.output == exec1.output
        assert calls == {"extract": 1, "transform": 1, "score": 1}
        assert [s.cache_hit for s in exec2.steps] == [True, True, True]

        # Run 3: modify downstream offset only -> step 1 stays cached, step 2 & 3 invalidate
        exec3 = sdk.run_pipeline(order_pipeline, dataset_id=joined_id, multiplier=2, offset=5)
        assert exec3.output["total"] == (2 + 5) + (4 + 5) + (6 + 5)
        assert calls == {"extract": 1, "transform": 2, "score": 2}
        assert [s.cache_hit for s in exec3.steps] == [True, False, False]

        # List pipelines persisted in DB
        listed = sdk.list_pipelines(pid)
        assert len(listed) == 3

        # 5. Validate full Project Lineage DAG
        lineage = sdk.get_lineage(pid)
        node_ids = {n["id"] for n in lineage["nodes"]}
        edges = lineage["edges"]
        edge_set = {(e["source"], e["target"], e["label"]) for e in edges}

        # Every edge must connect valid existing nodes (zero dangling references)
        for e in edges:
            assert e["source"] in node_ids
            assert e["target"] in node_ids

        # End-to-end platform lineage chain
        assert (f"dataset:{orders_id}", f"dataset:{clean_id}", "clean") in edge_set
        assert (f"dataset:{clean_id}", f"dataset:{feat_id}", "features") in edge_set
        assert (f"dataset:{feat_id}", f"dataset:{joined_id}", "join") in edge_set
        assert (f"dataset:{cust_id}", f"dataset:{joined_id}", "join") in edge_set
        assert (f"dataset:{joined_id}", f"train:{run_data['id']}", "trains_on") in edge_set
        assert (f"train:{run_data['id']}", f"model:{best_model['id']}", "produces_best") in edge_set
        assert (f"model:{best_model['id']}", f"version:{ver_id}", "registered_as") in edge_set
        assert (f"version:{ver_id}", f"deploy:{dep_id}", "deployed_to") in edge_set

        # Pipeline step dependencies + cross-link edges
        depends_edges = [e for e in edges if e["label"] == "depends_on"]
        assert len(depends_edges) >= 6  # 2 edges per run x 3 runs
        assert any(e["label"] == "consumes" and e["source"] == f"dataset:{joined_id}" for e in edges)
        assert any(e["label"] == "deploys" and e["target"] == f"deploy:{dep_id}" for e in edges)

        # Timeline & summary counts match real persisted state
        assert lineage["summary"]["pipelineRuns"] == 3
        assert lineage["summary"]["deployments"] == 2  # staging + promoted production endpoints
        assert len(lineage["timeline"]) > 0
    finally:
        sdk.close()

    # 6. Project cascade delete must remove PipelineRun & PipelineStepRun cleanly
    del_res = client.delete(f"/api/v1/projects/{pid}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
