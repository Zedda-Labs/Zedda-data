# AutoSage Data — Architecture Overview

## Service Topology

- **`apps/web`**: Next.js 16 (App Router) + React 19 + Zustand workspace for the 10-stage Data Intelligence & MLOps lifecycle, BI Studio canvas, Model Governance Registry, SaaS Auth/Org/Billing settings, and Enterprise AI & LLM Ops Command Center.
- **`services/core-engine`**: FastAPI backend powered by SQLAlchemy 2.0 Async (PostgreSQL / SQLite) + Alembic migrations, Polars, DuckDB, Scikit-Learn, LightGBM, XGBoost, Optuna, MLflow, PyTorch, Torchvision, ONNX/skl2onnx, and S3/MinIO storage.
  - **Auth & SaaS**: JWT + Personal API Keys (`routers/auth.py`), Multi-tenant Org isolation & RBAC (`services/auth_service.py`), Usage Ledger & Plan Quotas (`routers/billing.py`, `services/quota_service.py`).
  - **Data & BI**: File ingestion + encrypted Live DB/Cloud Connectors (`routers/connectors.py`), Polars/DuckDB profiling, cleaning, feature engineering, multi-table joins, and BI query slicing (`routers/datasets.py`, `routers/bi.py`).
  - **ML, DL, CV & Export**: Zero-leakage AutoML + Optuna HPO + MLflow + PyTorch Tabular MLP + Vision CNN/ResNet18/MobileNetV3/YOLO Object Detection + ONNX & Python script export (`routers/training.py`, `routers/vision.py`, `routers/export.py`).
  - **Governance & Serving**: Model Registry (`Draft -> Staging -> Production`), approval/overfit gates, rollback, audit logs, stage-routed inference, feedback, and PSI/KS drift (`routers/governance.py`, `routers/inference.py`).
  - **LLM Ops & AI Security**: Multi-provider OpenAI-compatible proxy, cost intelligence & budget hard-caps, PII redaction, prompt injection guardrails, and batch Prompt/RAG evaluations (`routers/llm_ops.py`).
- **`services/ml-worker`**: Out-of-process Redis queue worker (`autosage:jobs:queue`) executing heavy tabular AutoML and PyTorch CV training jobs asynchronously alongside the recurring drift-check & auto-retrain scheduler (`routers/scheduler.py`, `services/scheduler_service.py`).
- **`packages/sdk-python`**: Official `autosage` Python SDK supporting tabular & stage-routed `predict()`, image `predict_image()`, bounding-box `predict_boxes()`, `log_feedback()`, `start_run()` experiment tracking, `llm_chat()`, and `AutoSageOpenAIWrapper`.

## Infrastructure Stack (`docker-compose.yml`)

| Service | Image / Build | Purpose |
| --- | --- | --- |
| `postgres` | `postgres:16-alpine` | Primary multi-tenant relational metadata & audit database |
| `minio` | `minio/minio:latest` | S3-compatible object storage for Parquet datasets & model artifacts |
| `redis` | `redis:7-alpine` | Out-of-process compute job queue for `ml-worker` |
| `core-engine` | Python 3.12-slim + CPU PyTorch | FastAPI REST API + Alembic migrations |
| `ml-worker` | Python 3.12-slim + CPU PyTorch | Async AutoML/DL/CV worker & recurring drift scheduler |
| `web` | Node 20 Alpine | Next.js frontend workspace |
