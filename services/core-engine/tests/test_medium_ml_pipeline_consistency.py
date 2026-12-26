"""Regression tests for ML-04: sampling transparency, consistent decision threshold, explainability isInSample flag, and leak-free exported script."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import storage as s3
from helpers import isolated_app_client, wait_for_training_run
from services import code_export_service, ml_service


def test_ml04_sampling_transparency_and_consistent_decision_threshold():
    rng = np.random.default_rng(7)
    n_rows = 10050
    f1 = rng.normal(0.0, 1.0, size=n_rows)
    f2 = rng.uniform(0.0, 5.0, size=n_rows)
    y = np.where((f1 + 0.3 * f2) > 1.2, "yes", "no")
    df = pd.DataFrame({"f1": f1, "f2": f2, "target": y})

    res = ml_service.run_automl(
        df,
        target_column="target",
        problem_type="classification",
        test_size=0.2,
        cv_folds=2,
        include_neural_network=False,
        custom_config={"decision_threshold": 0.72},
    )
    assert res["wasSampled"] is True
    assert res["sampledFromRows"] == n_rows
    assert res["sampledRows"] == 10000

    # When decision_threshold=0.72 is applied, both trainScore & testScore reflect threshold-consistent predictions
    lr = next(m for m in res["models"] if m["algorithm"] == "Logistic Regression")
    assert lr["decisionThreshold"] == pytest.approx(0.72)

    # Verify threshold actually changes trainScore vs default threshold 0.25 on identical data
    res_low = ml_service.run_automl(
        df.head(120),
        target_column="target",
        problem_type="classification",
        test_size=0.2,
        cv_folds=2,
        include_neural_network=False,
        custom_config={"decision_threshold": 0.15},
    )
    res_high = ml_service.run_automl(
        df.head(120),
        target_column="target",
        problem_type="classification",
        test_size=0.2,
        cv_folds=2,
        include_neural_network=False,
        custom_config={"decision_threshold": 0.88},
    )
    lr_low = next(m for m in res_low["models"] if m["algorithm"] == "Logistic Regression")
    lr_high = next(m for m in res_high["models"] if m["algorithm"] == "Logistic Regression")
    assert lr_low["trainScore"] != lr_high["trainScore"] or lr_low["cvScore"] != lr_high["cvScore"]


def test_ml04_explainability_is_in_sample_flag(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_ml04_exp_") as (client, _, _, _):
        pid = client.post("/api/v1/projects", json={"name": "ExplainSampleFlag"}).json()["id"]
        rng = np.random.default_rng(19)
        lines = ["f1,f2,target"]
        for i in range(60):
            x1 = round(float(rng.normal(0, 2)), 3)
            x2 = round(float(rng.uniform(0, 10)), 3)
            lines.append(f"{x1},{x2},{'yes' if x1 + 0.2 * x2 > 1.0 else 'no'}")

        ds = client.post(
            "/api/v1/datasets/upload",
            data={"project_id": pid},
            files={"file": ("ml04.csv", "\n".join(lines).encode(), "text/csv")},
        ).json()
        tr = client.post(
            f"/api/v1/training/{pid}/run",
            json={"dataset_id": ds["id"], "target_column": "target", "problem_type": "classification", "include_neural_network": False},
        ).json()
        run = wait_for_training_run(client, tr["id"])
        best_id = next(m["id"] for m in run["models"] if m["is_best"])

        # Held-out split exists -> isInSample must be False
        exp1 = client.post(f"/api/v1/training/runs/{run['id']}/models/{best_id}/explain").json()
        assert exp1["isInSample"] is False

        # Pick another model whose cached explainability is empty, and simulate missing eval_split artifact -> isInSample True
        other_id = next(m["id"] for m in run["models"] if m["id"] != best_id)
        orig_dl = s3.download_file

        def _missing_split(bucket, key):
            if str(key).endswith("eval_split.joblib"):
                raise FileNotFoundError("eval_split purged")
            return orig_dl(bucket, key)

        monkeypatch.setattr(s3, "download_file", _missing_split)
        exp2 = client.post(f"/api/v1/training/runs/{run['id']}/models/{other_id}/explain").json()
        assert exp2["isInSample"] is True


def test_ml04_exported_pipeline_is_leak_free_and_preserves_fix_invalid_and_sql(tmp_path):
    csv_path = tmp_path / "ml04_export.csv"
    lines = ["grp,x,y,target"]
    for i in range(60):
        grp = "A" if i % 2 == 0 else "B"
        x_val = "?" if i == 5 else str(float(i + 1))
        y_val = float((i % 7) * 3 + 2)
        t_val = "yes" if (i % 7) > 3 else "no"
        lines.append(f"{grp},{x_val},{y_val},{t_val}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    script = code_export_service.generate_python_script(
        project_name="LeakFree Export",
        filename="ml04_export.csv",
        file_format="csv",
        cleaning_steps=[
            {"type": "fix_invalid", "column": "x", "params": {"invalid_values": ["?"]}},
            {"type": "convert_type", "column": "x", "params": {"new_type": "float"}},
            {"type": "fill_missing", "column": "x", "params": {"strategy": "median"}},
            {"type": "scale_numeric", "column": "y", "params": {"method": "standard"}},
        ],
        feature_steps=[
            {"op": "sql_expression", "sourceColumns": ["y"], "outputColumn": "y_doubled", "params": {"expression": "y * 2 + 1"}},
            {"op": "aggregate", "sourceColumns": ["grp", "y"], "outputColumn": "grp_y_mean", "params": {"func": "mean"}},
        ],
        target_column="target",
        feature_columns=["x", "y", "y_doubled", "grp_y_mean"],
        problem_type="classification",
        best_model_name="Random Forest",
        best_model_metrics={"accuracy": 0.9},
        numeric_cols=["x", "y", "y_doubled", "grp_y_mean"],
        categorical_cols=[],
    )

    # Assert post-split placement of statistical ops and inclusion of fix_invalid & sql_expression
    split_pos = script.index("train_test_split(")
    fill_pos = script.index("df_train['x'].median()")
    agg_pos = script.index("df_train.groupby('grp')")
    assert fill_pos > split_pos, "fill_missing median leaked before train_test_split"
    assert agg_pos > split_pos, "aggregate groupby leaked before train_test_split"
    assert "df_clean['x'].astype(str).isin(_inv)" in script
    assert "df_features['y_doubled']" in script

    import subprocess
    import sys

    script_file = tmp_path / "run_export.py"
    script_file.write_text(script, encoding="utf-8")
    proc = subprocess.run([sys.executable, str(script_file)], cwd=str(tmp_path), capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
