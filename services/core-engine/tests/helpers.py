import time


def wait_for_training_run(client, run_id: str, timeout: float = 90.0) -> dict:
    """Poll GET /api/v1/training/runs/{run_id} until completed or failed."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/training/runs/{run_id}")
        assert res.status_code == 200, res.text
        last = res.json()
        if last.get("status") in ("completed", "failed"):
            return last
        time.sleep(0.15)
    raise AssertionError(f"Training run {run_id} did not finish within {timeout}s; last={last}")
