"""
Async Event-Loop & Bounded Offload Helpers (PERF-01)

Provides bounded CPU/IO worker-pool execution and non-blocking Polars serialization
so heavy ML inference, PSI drift, ONNX export, and Parquet/CSV conversions never
block FastAPI's asyncio event loop or exhaust default thread pools.
"""

from __future__ import annotations

import asyncio
import atexit
import io
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Callable, Optional, TypeVar

import polars as pl

T = TypeVar("T")

_CPU_WORKERS = max(2, min(8, (os.cpu_count() or 2)))
_CPU_EXECUTOR = ThreadPoolExecutor(max_workers=_CPU_WORKERS, thread_name_prefix="autosage_cpu")
_LOOP_SEMAPHORES: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _shutdown_executor() -> None:
    _CPU_EXECUTOR.shutdown(wait=False)


atexit.register(_shutdown_executor)


def _get_loop_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _LOOP_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_CPU_WORKERS)
        _LOOP_SEMAPHORES[loop] = sem
    return sem


async def run_cpu_bound(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Execute CPU-bound synchronous work on a bounded executor with backpressure."""
    loop = asyncio.get_running_loop()
    sem = _get_loop_semaphore()
    call = partial(fn, *args, **kwargs) if kwargs else partial(fn, *args)
    async with sem:
        return await loop.run_in_executor(_CPU_EXECUTOR, call)


def df_to_parquet_bytes(df: pl.DataFrame) -> bytes:
    """Serialize a Polars DataFrame to Parquet bytes cleanly (intended for thread offload)."""
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


def df_to_csv_bytes(df: pl.DataFrame) -> bytes:
    """Serialize a Polars DataFrame to CSV bytes cleanly (intended for thread offload)."""
    buf = io.BytesIO()
    df.write_csv(buf)
    return buf.getvalue()


def read_parquet_bytes(raw_bytes: bytes) -> pl.DataFrame:
    """Deserialize Parquet bytes into a Polars DataFrame cleanly (intended for thread offload)."""
    return pl.read_parquet(io.BytesIO(raw_bytes))


def extract_baseline_from_parquet(
    raw_bytes: bytes,
    feature_columns: list[str],
    target_column: Optional[str],
    extractor: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """Read Parquet bytes and compute baseline drift distributions off the event loop."""
    df = pl.read_parquet(io.BytesIO(raw_bytes)).to_pandas()
    target_series = df[target_column] if target_column and target_column in df.columns else None
    return extractor(df, feature_columns, target_series=target_series)
