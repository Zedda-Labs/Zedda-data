# AutoSage ML Worker (`services/ml-worker`)

Out-of-process compute worker for heavy **AutoML, Optuna HPO, PyTorch Tabular MLP, Computer Vision (CNN / ResNet18 / MobileNetV3 / YOLO)** training jobs and **recurring drift-triggered auto-retraining** schedules.

## Architecture

- **Queue Backend**: Redis list `autosage:jobs:queue` (`REDIS_URL`).
- **Dispatch Mode**: Controlled in `core-engine` via `WORKER_MODE=redis` (or `inline` for local single-process development).
- **Status Sync**: Jobs update `TrainingRun` (`queued -> running -> completed | failed`) and upload `.joblib` / `.pt` / `.onnx` artifacts directly to PostgreSQL and MinIO/S3.
- **Scheduler**: Ticks `ScheduledJob` entries (`drift_retrain`), computes live PSI drift, and automatically triggers retraining + Staging model registration when the PSI threshold is breached.

## Run Locally

```bash
cd services/ml-worker
python worker.py
```
