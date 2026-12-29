import pytest

from helpers import approve_suggested_types, isolated_app_client, wait_for_training_run


@pytest.fixture()
def isolated_env(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p5b_") as env:
        yield env


def test_visual_join_compile_dry_run_materialize_and_sql_injection_blocking(isolated_env):
    """Phase B: sqlglot visual join AST compiler supports multi-table joins, filters, computed cols, and blocks injection."""
    http_client, _, _, _ = isolated_env

    proj = http_client.post("/api/v1/projects", json={"name": "Visual Join Project"}).json()
    pid = proj["id"]

    customers_csv = "customer_id,segment,tenure\n1,pro,12\n2,free,3\n3,pro,24\n"
    orders_csv = "order_id,customer_id,amount\n10,1,100.0\n11,2,20.0\n12,3,200.0\n"

    c_up = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("customers.csv", customers_csv.encode("utf-8"), "text/csv")},
    ).json()
    o_up = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("orders.csv", orders_csv.encode("utf-8"), "text/csv")},
    ).json()

    c_id = approve_suggested_types(http_client, c_up["id"])
    o_id = approve_suggested_types(http_client, o_up["id"])
    initial_ds_count = len(http_client.get(f"/api/v1/projects/{pid}").json()["datasets"])

    # 1. Dry-run preview with filter & computed SQL column
    dry = http_client.post(
        "/api/v1/datasets/compile-visual-join",
        json={
            "project_id": pid,
            "nodes": [
                {"dataset_id": c_id, "alias": "t1"},
                {"dataset_id": o_id, "alias": "t2"},
            ],
            "edges": [
                {"left_alias": "t1", "left_key": "customer_id", "right_alias": "t2", "right_key": "customer_id", "join_type": "inner"}
            ],
            "filters": [{"alias": "t1", "column": "segment", "op": "eq", "value": "pro"}],
            "computed_columns": [{"name": "with_tax", "expression": "ROUND(t2.amount * 1.18, 2)"}],
            "dry_run": True,
            "preview_limit": 10,
        },
    )
    assert dry.status_code == 200, dry.text
    dry_data = dry.json()
    assert dry_data["dry_run"] is True
    assert "INNER JOIN" in dry_data["sql"].upper()
    assert dry_data["row_count"] == 2
    assert "with_tax" in dry_data["columns"]
    assert dry_data["rows"][0]["with_tax"] in (118.0, 236.0)

    # Confirm dry-run did not persist a new Dataset row
    before_mat = http_client.get(f"/api/v1/projects/{pid}").json()["datasets"]
    assert len(before_mat) == initial_ds_count

    # 2. Block dangerous SQL constructs cleanly with HTTP 400
    for evil_expr in (
        "DROP TABLE t1",
        "read_csv('/etc/passwd')",
        "1; ATTACH '/tmp/evil.db' AS e",
        "1 -- bypass",
    ):
        bad = http_client.post(
            "/api/v1/datasets/compile-visual-join",
            json={
                "project_id": pid,
                "nodes": [
                    {"dataset_id": c_id, "alias": "t1"},
                    {"dataset_id": o_id, "alias": "t2"},
                ],
                "edges": [
                    {"left_alias": "t1", "left_key": "customer_id", "right_alias": "t2", "right_key": "customer_id", "join_type": "inner"}
                ],
                "computed_columns": [{"name": "evil_col", "expression": evil_expr}],
                "dry_run": True,
            },
        )
        assert bad.status_code == 400, f"Expression '{evil_expr}' should fail with 400, got {bad.status_code}"

    # 3. Materialize Parquet joined dataset
    mat = http_client.post(
        "/api/v1/datasets/compile-visual-join",
        json={
            "project_id": pid,
            "nodes": [
                {"dataset_id": c_id, "alias": "t1"},
                {"dataset_id": o_id, "alias": "t2"},
            ],
            "edges": [
                {"left_alias": "t1", "left_key": "customer_id", "right_alias": "t2", "right_key": "customer_id", "join_type": "left"}
            ],
            "computed_columns": [{"name": "avg_per_mo", "expression": "ROUND(t2.amount / NULLIF(t1.tenure, 0), 2)"}],
            "output_name": "customers_orders_joined",
            "dry_run": False,
        },
    )
    assert mat.status_code == 200, mat.text
    mat_data = mat.json()
    assert mat_data["dry_run"] is False
    assert mat_data["dataset"]["stage"] == "joined"
    assert mat_data["dataset"]["row_count"] == 3
    assert mat_data["profile"]["colCount"] >= 6


def test_sql_expression_feature_engineering_safe_and_blocked(isolated_env):
    """Phase B: sql_expression feature step evaluates safe SQL expressions and rejects dangerous ones."""
    http_client, _, _, _ = isolated_env
    proj = http_client.post("/api/v1/projects", json={"name": "SQL Expr Feature Project"}).json()
    pid = proj["id"]

    csv_data = "tenure,amount,churn\n4,100.0,1\n10,200.0,0\n0,50.0,1\n"
    raw_did = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("feat.csv", csv_data.encode("utf-8"), "text/csv")},
    ).json()["id"]
    did = approve_suggested_types(http_client, raw_did)

    ok = http_client.post(
        f"/api/v1/datasets/{did}/features",
        json={
            "steps": [
                {
                    "op": "sql_expression",
                    "outputColumn": "monthly_rate",
                    "params": {"expression": "ROUND(amount / NULLIF(tenure, 0), 2)"},
                }
            ]
        },
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["after_col_count"] == 4

    prev = http_client.get(f"/api/v1/datasets/{ok.json()['dataset_id']}/preview?max_rows=5").json()
    rates = [r["monthly_rate"] for r in prev["rows"]]
    assert rates[0] == 25.0 and rates[1] == 20.0 and rates[2] is None

    # Dangerous SQL expression MUST return 400
    blocked = http_client.post(
        f"/api/v1/datasets/{did}/features",
        json={
            "steps": [
                {
                    "op": "sql_expression",
                    "outputColumn": "bad_col",
                    "params": {"expression": "read_parquet('/tmp/a.parquet')"},
                }
            ]
        },
    )
    assert blocked.status_code == 400


def test_custom_training_config_mlp_threshold_and_serving_post_processing(isolated_env):
    """Phase B: Bounded CustomTrainingConfig applies PyTorch MLP dims, LGBM overrides, threshold & label_map in serving."""
    http_client, _, _, _ = isolated_env
    proj = http_client.post("/api/v1/projects", json={"name": "LowCode ML Overrides"}).json()
    pid = proj["id"]

    csv_lines = ["x1,x2,churn"]
    for i in range(44):
        x1 = float(i % 10)
        x2 = float((i * 2) % 8)
        churn = "yes" if (x1 + x2) > 8.0 else "no"
        csv_lines.append(f"{x1},{x2},{churn}")
    did = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("train.csv", ("\n".join(csv_lines) + "\n").encode("utf-8"), "text/csv")},
    ).json()["id"]

    # Bounds rejection: hidden dim > 512 or unknown lgbm key returns 422
    bad_cfg = http_client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": did,
            "target_column": "churn",
            "problem_type": "classification",
            "custom_config": {"mlp_hidden_dims": [1024]},
        },
    )
    assert bad_cfg.status_code == 422

    bad_lgbm = http_client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": did,
            "target_column": "churn",
            "problem_type": "classification",
            "custom_config": {"lgbm_params": {"arbitrary_eval": 1}},
        },
    )
    assert bad_lgbm.status_code == 422

    # Valid bounded Low-Code config with custom PyTorch MLP [48, 24], class weights, threshold=0.20, label_map
    tr = http_client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": did,
            "target_column": "churn",
            "problem_type": "classification",
            "test_size": 0.2,
            "cv_folds": 3,
            "include_neural_network": True,
            "dl_epochs": 5,
            "custom_config": {
                "mlp_hidden_dims": [48, 24],
                "mlp_dropout": 0.1,
                "mlp_learning_rate": 0.004,
                "class_weight_balanced": True,
                "decision_threshold": 0.20,
                "label_map": {"no": "Safe", "yes": "Churn_Flag"},
                "lgbm_params": {"n_estimators": 30, "learning_rate": 0.08, "max_depth": 4},
            },
        },
    )
    assert tr.status_code == 202, tr.text
    run_data = wait_for_training_run(http_client, tr.json()["id"])
    assert run_data["status"] == "completed", run_data

    mlp = next(m for m in run_data["models"] if m["algorithm"] == "PyTorch Tabular MLP")
    assert mlp["params"]["hidden_dims"] == [48, 24]
    assert mlp["decision_threshold"] == 0.20
    assert mlp["label_map"] == {"no": "Safe", "yes": "Churn_Flag"}

    dep = http_client.post(f"/api/v1/projects/{pid}/deploy", json={"model_artifact_id": mlp["id"]}).json()
    dep_id = dep["id"]
    dep_key = dep["api_key"]

    # Ambiguous mid-point test record should predict Churn_Flag at threshold 0.10, and Safe at threshold 0.95
    low_t = http_client.patch(
        f"/api/v1/deployments/{dep_id}/post-processing",
        json={"decision_threshold": 0.05, "label_map": {"no": "Safe", "yes": "Churn_Flag"}},
    )
    assert low_t.status_code == 200, low_t.text

    p_low = http_client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {dep_key}"},
        json={"features": {"x1": 5.0, "x2": 4.0}},
    ).json()
    assert p_low["prediction"] == "Churn_Flag"

    high_t = http_client.patch(
        f"/api/v1/deployments/{dep_id}/post-processing",
        json={"decision_threshold": 0.95, "label_map": {"no": "Safe", "yes": "Churn_Flag"}},
    )
    assert high_t.status_code == 200
    p_high = http_client.post(
        f"/api/v1/predict/{dep_id}",
        headers={"Authorization": f"Bearer {dep_key}"},
        json={"features": {"x1": 5.0, "x2": 4.0}},
    ).json()
    assert p_high["prediction"] == "Safe"

    # Batch predict also applies exact threshold + label_map
    batch = http_client.post(
        f"/api/v1/predict/{dep_id}/batch",
        headers={"Authorization": f"Bearer {dep_key}"},
        json={"records": [{"x1": 5.0, "x2": 4.0}, {"x1": 1.0, "x2": 1.0}]},
    )
    assert batch.status_code == 200
    assert all(item["prediction"] == "Safe" for item in batch.json()["predictions"])


def test_custom_training_config_regression_overrides(isolated_env):
    """Regression Low-Code lgbm_params/xgb_params/mlp_hidden_dims overrides must not fail with duplicate kwargs."""
    http_client, _, _, _ = isolated_env
    proj = http_client.post("/api/v1/projects", json={"name": "LowCode Regression"}).json()
    pid = proj["id"]

    csv_lines = ["x1,x2,y"]
    for i in range(40):
        x1 = float(i)
        x2 = float((i * 2) % 9)
        y = round(2.5 * x1 - 1.2 * x2 + 4.0, 2)
        csv_lines.append(f"{x1},{x2},{y}")
    did = http_client.post(
        "/api/v1/datasets/upload",
        data={"project_id": pid},
        files={"file": ("reg.csv", ("\n".join(csv_lines) + "\n").encode("utf-8"), "text/csv")},
    ).json()["id"]

    tr = http_client.post(
        f"/api/v1/training/{pid}/run",
        json={
            "dataset_id": did,
            "target_column": "y",
            "problem_type": "regression",
            "test_size": 0.2,
            "cv_folds": 2,
            "include_neural_network": True,
            "dl_epochs": 5,
            "custom_config": {
                "mlp_hidden_dims": [32, 16],
                "mlp_dropout": 0.1,
                "mlp_learning_rate": 0.004,
                "lgbm_params": {"n_estimators": 32, "learning_rate": 0.08, "max_depth": 4},
                "xgb_params": {"n_estimators": 30, "learning_rate": 0.09, "max_depth": 4},
            },
        },
    )
    assert tr.status_code == 202, tr.text
    run_data = wait_for_training_run(http_client, tr.json()["id"])
    assert run_data["status"] == "completed", run_data

    by_alg = {m["algorithm"]: m for m in run_data["models"]}
    assert by_alg["LightGBM"]["status"] == "trained"
    assert by_alg["LightGBM"]["params"]["n_estimators"] == 32
    assert by_alg["XGBoost"]["status"] == "trained"
    assert by_alg["XGBoost"]["params"]["n_estimators"] == 30
    assert by_alg["PyTorch Tabular MLP"]["status"] == "trained"
    assert by_alg["PyTorch Tabular MLP"]["params"]["hidden_dims"] == [32, 16]

