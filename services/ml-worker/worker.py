"""
AutoSage ML Worker — Out-of-Process Redis Compute Queue & Scheduler Daemon (Task 3.4)
Consumes AutoML & Computer Vision training jobs from `autosage:jobs:queue` and
ticks recurring drift-check & auto-retrain schedules.
"""

import asyncio
import json
import logging
import os
import pathlib
import sys
import time

# Allow importing shared ORM models, config, database, and services from core-engine
_HERE = pathlib.Path(__file__).resolve().parent
_CORE_DIR = _HERE.parent / "core-engine"
if _CORE_DIR.exists() and str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import redis  # noqa: E402
from config import settings  # noqa: E402
from database import create_tables  # noqa: E402
from routers import training, vision  # noqa: E402
from services import scheduler_service  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("autosage.ml_worker")

QUEUE_KEY = "autosage:jobs:queue"


def enqueue_training_job(payload: dict) -> bool:
    """Push a training/CV job onto Redis queue. Returns False if Redis is unavailable."""
    try:
        client = redis.Redis.from_url(settings.REDIS_URL, socket_connect_timeout=1.0, socket_timeout=1.0)
        client.rpush(QUEUE_KEY, json.dumps(payload))
        return True
    except Exception as e:
        logger.warning(f"Redis enqueue unavailable ({e}); falling back to inline task")
        return False


async def process_job_payload(payload: dict) -> None:
    """Execute one dequeued tabular or vision training job."""
    job_type = payload.get("type")
    if job_type == "tabular_train":
        await training._execute_training_job(
            run_id=payload["run_id"],
            dataset_id=payload["dataset_id"],
            project_id=payload["project_id"],
            target_column=payload.get("target_column"),
            problem_type=payload["problem_type"],
            test_size=float(payload.get("test_size", 0.2)),
            cv_folds=int(payload.get("cv_folds", 5)),
            feature_columns=payload.get("feature_columns"),
            include_neural_network=bool(payload.get("include_neural_network", True)),
            dl_epochs=int(payload.get("dl_epochs", 20)),
            enable_optuna=bool(payload.get("enable_optuna", False)),
            optuna_trials=int(payload.get("optuna_trials", 8)),
            custom_config=payload.get("custom_config"),
        )
    elif job_type == "vision_train":
        await vision._execute_vision_training_job(
            run_id=payload["run_id"],
            dataset_id=payload["dataset_id"],
            project_id=payload["project_id"],
            epochs=int(payload.get("epochs", 12)),
            image_size=int(payload.get("image_size", 48)),
            learning_rate=float(payload.get("learning_rate", 0.003)),
            test_size=float(payload.get("test_size", 0.2)),
            architecture=payload.get("architecture", "compact_cnn"),
            pretrained=bool(payload.get("pretrained", True)),
            task_type=payload.get("task_type", "classification"),
        )
    else:
        logger.warning(f"Unknown job type received by ml-worker: {job_type}")


async def run_worker_loop(once: bool = False):
    settings.validate_production_security()
    await create_tables()
    client = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
    logger.info(f"AutoSage ML Worker listening on Redis queue '{QUEUE_KEY}' ({settings.REDIS_URL})")
    last_sched_tick = 0.0

    while True:
        item = client.blpop(QUEUE_KEY, timeout=2)
        if item:
            _, raw = item
            try:
                payload = json.loads(raw)
                logger.info(f"Processing job: {payload.get('type')} run_id={payload.get('run_id')}")
                await process_job_payload(payload)
            except Exception as e:
                logger.exception(f"Worker failed processing job: {e}")
            if once:
                break

        now = time.monotonic()
        if settings.ENABLE_SCHEDULER and (now - last_sched_tick) >= 30.0:
            last_sched_tick = now
            try:
                await scheduler_service.run_due_jobs_tick()
            except Exception as e:
                logger.warning(f"Worker scheduler tick warning: {e}")

        if once:
            break


if __name__ == "__main__":
    asyncio.run(run_worker_loop(once=os.getenv("WORKER_RUN_ONCE") == "1"))

