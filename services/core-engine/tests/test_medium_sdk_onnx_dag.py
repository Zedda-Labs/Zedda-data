import logging
import pathlib
import sys
import threading

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SDK_PKG_DIR = REPO_ROOT / "packages" / "sdk-python"
if str(SDK_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_PKG_DIR))

from autosage import AutoSageClient, LoadedModel, pipeline, step  # noqa: E402
from autosage.pipeline import _STEP_ARTIFACT_CACHE, _canonicalize_for_hash  # noqa: E402


def test_sdk02_onnx_predict_decodes_zipmap_false_float_probability_arrays():
    """Verify _predict_local_onnx decodes 2D/1D ndarray probability tensors (zipmap=False)."""
    client = AutoSageClient(base_url="http://127.0.0.1:9999", project_id="p_onnx")

    class _InputMeta:
        name = "float_input"
        type = "tensor(float)"
        shape = [None, 2]

    class _FakeOnnxSession:
        def get_inputs(self):
            return [_InputMeta()]

        def run(self, _, feed):
            # Simulate sklearn ONNX export with zipmap=False: labels ndarray + (1, C) float probs ndarray
            return [np.array([1], dtype=np.int64), np.array([[0.18, 0.82]], dtype=np.float32)]

    model = LoadedModel(
        client,
        {
            "project_id": "p_onnx",
            "deployment_id": "dep_1",
            "problem_type": "classification",
            "feature_columns": ["a", "b"],
            "target_classes": ["no_churn", "churn"],
        },
        onnx_session=_FakeOnnxSession(),
    )
    pred = model.predict({"a": 1.0, "b": 2.0}, auto_monitor=False)

    assert pred.prediction == "churn"
    assert pred.probability == pytest.approx(0.82, abs=1e-4)
    assert pred.probabilities == {"no_churn": pytest.approx(0.18, abs=1e-4), "churn": pytest.approx(0.82, abs=1e-4)}
    client.close()


def test_sdk02_dataframe_hash_differentiates_rows_past_512_bytes():
    """Verify DataFrames differing only beyond byte 512 produce distinct cache hashes."""
    rows_a = [{"idx": i, "text": f"row_{i:04d}_prefix_padding_for_long_table"} for i in range(60)]
    rows_b = [dict(r) for r in rows_a]
    rows_b[-1]["text"] = "MODIFIED_TAIL_ROW_VALUE"

    df_a = pd.DataFrame(rows_a)
    df_b = pd.DataFrame(rows_b)

    assert _canonicalize_for_hash(df_a) != _canonicalize_for_hash(df_b)

    arr_a = np.arange(300, dtype=np.float64)
    arr_b = arr_a.copy()
    arr_b[-1] = -999.0
    assert _canonicalize_for_hash(arr_a) != _canonicalize_for_hash(arr_b)


def test_sdk02_pipeline_threadsafe_cache_no_false_scalar_edges_and_persistence_warning(caplog):
    """Verify thread-safe LRU caching, no false edges from trivial scalars, and warning when unpersisted."""
    _STEP_ARTIFACT_CACHE.clear()

    @step(cache=True)
    def produce_flag() -> int:
        return 1

    @step(cache=True)
    def independent_step(factor: int = 1) -> int:
        return factor * 42

    @pipeline(name="scalar_isolation_test", cache=True)
    def sample_pipe():
        _flag = produce_flag()
        # `factor` relies on default 1 — must NOT create a false depends_on edge from produce_flag()!
        return independent_step()

    with caplog.at_level(logging.WARNING, logger="autosage.pipeline"):
        out, run_meta = sample_pipe._execute()

    assert out == 42
    assert run_meta["persisted"] is False
    assert "without server persistence" in caplog.text
    steps = run_meta["steps"]
    assert len(steps) == 2
    assert steps[1]["upstream_step_ids"] == []

    # Concurrent multi-threaded execution must not raise dict-mutation RuntimeError
    errors = []

    def _worker(idx: int):
        try:
            @step(cache=True)
            def compute_threaded(v: int) -> int:
                return v + 10

            @pipeline(name="threaded_pipe", cache=True)
            def tpipe(v: int):
                return compute_threaded(v=v)

            res = tpipe(v=idx % 4)
            assert res == (idx % 4) + 10
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert errors == []
