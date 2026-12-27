import asyncio
import pathlib
import tempfile

import pytest

from helpers import isolated_app_client
from services import data_service, upload_security


@pytest.fixture()
def isolated_client(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_f6_") as (client, _, _, storage_dir):
        yield client, storage_dir


def test_f6_streaming_upload_temp_cleanup_on_success_and_failure_and_limits(isolated_client, tmp_path, monkeypatch):
    client, _ = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "F6 Streaming"}).json()["id"]

    # Track temporary upload files created during dataset upload via a dedicated temp dir
    scoped_tmp = tmp_path / "f6_upload_tmp"
    scoped_tmp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(scoped_tmp))

    # 1. Must use streaming disk helper (not in-memory read_upload_bounded) in upload_dataset
    assert hasattr(upload_security, "stream_upload_to_tempfile")
    assert hasattr(data_service, "load_to_polars_from_path")

    # 2. Successful CSV upload must delete all temporary files cleanly
    good_csv = b"code,val\n00123,10\n00456,20\n"
    r_ok = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("ok.csv", good_csv, "text/csv")},
    )
    assert r_ok.status_code == 200, r_ok.text
    assert list(scoped_tmp.iterdir()) == []

    # 3. Failure during parse (invalid JSON) must still delete temporary files
    r_bad_parse = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("broken.json", b"{not valid json", "application/json")},
    )
    assert r_bad_parse.status_code == 422
    assert list(scoped_tmp.iterdir()) == []

    # 4. Size limit enforcement (> MAX_FILE_SIZE_BYTES) aborts with 413 and deletes partial temp file
    from routers import datasets as ds_router

    monkeypatch.setattr(ds_router, "MAX_FILE_SIZE_BYTES", 1024)
    oversized = ("a,b\n" + "00123,xyz\n" * 300).encode("utf-8")
    r_big = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("too_big.csv", oversized, "text/csv")},
    )
    assert r_big.status_code == 413
    assert list(scoped_tmp.iterdir()) == []


def test_f6_streaming_upload_peak_memory_below_inmemory_duplication(isolated_client):
    import gc
    import tracemalloc

    client, _ = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "F6 Peak Mem"}).json()["id"]

    # Generate a 10 MB synthetic CSV on disk and verify traced Python heap peak stays far below 10 MB
    row = b"00123,hello_world_value_payload,99.5,category_alpha\n"
    reps = (10 * 1024 * 1024) // len(row)
    csv_bytes = b"id_col,text_col,num_col,cat_col\n" + (row * reps)
    file_size = len(csv_bytes)

    # Note: TestClient itself allocates the request body when constructing multipart in-process,
    # so call stream_upload_to_tempfile directly + parse/write parquet via disk to verify handler allocation
    class _ChunkedUpload:
        def __init__(self, total_bytes: int, chunk_size: int = 1024 * 1024):
            self.filename = "gen_10mb.csv"
            self.size = None
            self._remaining = total_bytes
            self._chunk_size = chunk_size
            self._chunk_payload = row * max(1, chunk_size // len(row))

        async def read(self, n: int = -1) -> bytes:
            if self._remaining <= 0:
                return b""
            take = min(self._remaining, n if n > 0 else self._chunk_size, len(self._chunk_payload))
            self._remaining -= take
            return self._chunk_payload[:take]

    gc.collect()
    tracemalloc.start()
    tmp_path, total = asyncio.run(
        upload_security.stream_upload_to_tempfile(_ChunkedUpload(file_size), max_bytes=500 * 1024 * 1024, suffix=".csv")
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    try:
        assert total == file_size
        # Streaming chunked to disk should allocate < 3 MB peak Python memory for a 10 MB upload (vs >10 MB if buffered)
        assert peak < 3 * 1024 * 1024, f"Expected peak < 3 MB while streaming, got {peak / (1024 * 1024):.2f} MB"
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    # Keep endpoint smoke check with proj_id
    r = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("small.csv", b"a,b\n00123,1\n", "text/csv")},
    )
    assert r.status_code == 200
