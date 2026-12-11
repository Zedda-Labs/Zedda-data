# AutoSage Core Engine — Quick Start Guide

## What is this?

The `core-engine` is the production Python backend for AutoSage.
It replaces the in-browser Pyodide WASM execution with a fast, scalable FastAPI service.

- **Data Engine:** DuckDB + Polars (sub-second profiling on GB-scale files)
- **ML Engine:** Scikit-learn Pipelines + LightGBM + XGBoost (zero data leakage)
- **MLOps:** MLflow tracking + S3/MinIO model artifact storage
- **API:** REST endpoints with API key auth (real cURL-able predictions)

---

## Local Development Setup

### Step 1 — Install Python dependencies

```bash
cd mini-services/core-engine
pip install -r requirements.txt
```

### Step 2 — Configure environment

```bash
cp .env.example .env
```

Open `.env` and update:
- `DATABASE_URL` — SQLite works for local dev (default: `sqlite+aiosqlite:///./autosage.db`)
- `S3_ENDPOINT_URL` — Keep as `http://localhost:9000` for local MinIO
- `MLFLOW_TRACKING_URI` — Keep as `http://localhost:5000` for local MLflow

### Step 3 — (Optional but recommended) Start MinIO + MLflow

Using Docker:

```bash
# MinIO — S3-compatible local object storage
docker run -d -p 9000:9000 -p 9001:9001 \
  -e MINIO_ROOT_USER=minioadmin \
  -e MINIO_ROOT_PASSWORD=minioadmin \
  --name minio \
  minio/minio server /data --console-address ":9001"

# MLflow — Experiment tracking server
mlflow server --host 0.0.0.0 --port 5000
```

MinIO dashboard: http://localhost:9001 (user: minioadmin, pass: minioadmin)
MLflow dashboard: http://localhost:5000

### Step 4 — Start the FastAPI server

```bash
uvicorn main:app --reload --port 8001
```

### Step 5 — Verify it's running

```bash
curl http://127.0.0.1:8001/health
# Expected: {"status": "ok", "service": "autosage-core-engine"}
```

Interactive API docs: **http://127.0.0.1:8001/docs**

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `POST` | `/api/v1/datasets/upload` | Upload CSV/Excel/Parquet/JSON |
| `POST` | `/api/v1/datasets/{id}/profile` | Compute dataset profile |
| `GET` | `/api/v1/datasets/{id}/preview` | Preview first N rows |
| `POST` | `/api/v1/datasets/{id}/clean` | Apply cleaning steps |
| `GET` | `/api/v1/datasets/{id}/auto-clean-steps` | Get Cortex cleaning recommendations |
| `GET` | `/api/v1/datasets/{id}/download` | Download cleaned CSV/Parquet |
| `POST` | `/api/v1/training/{project_id}/run` | Start AutoML training run |
| `GET` | `/api/v1/training/{project_id}/runs` | List training runs |
| `POST` | `/api/v1/projects/{project_id}/deploy` | Deploy a trained model |
| `GET` | `/api/v1/projects/{project_id}/deployments` | List deployments |
| `POST` | `/api/v1/predict/{deployment_id}` | **Run a prediction (API key auth)** |
| `POST` | `/api/v1/projects/{project_id}/deployments/{id}/drift` | Compute PSI drift report |
| `GET` | `/api/v1/export/projects/{project_id}/python` | Export standalone Python script |

---

## Demo Day: Live cURL Prediction

After deploying a model from the AutoSage UI, copy the cURL command from the Deploy stage:

```bash
curl -X POST http://localhost:8000/api/v1/predict/YOUR_DEPLOYMENT_ID \
  -H "Authorization: Bearer sec_live_YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"features": {"age": 34, "fare": 72.5, "pclass": 1}}'
```

Expected response:
```json
{
  "deployment_id": "dep_...",
  "prediction": 1,
  "probability": 0.87,
  "probabilities": {"0": 0.13, "1": 0.87},
  "latency_ms": 12.4,
  "timestamp": "2026-07-24T12:00:00"
}
```

---

## Production Deployment

Deploy to **Render** or **Railway** in under 5 minutes:

```bash
# Render: Connect your repo, set Build Command and Start Command:
Build: pip install -r requirements.txt
Start: uvicorn main:app --host 0.0.0.0 --port $PORT
```

Set environment variables for `DATABASE_URL`, `S3_*`, and `MLFLOW_TRACKING_URI` in the hosting dashboard.

---

## Project Structure

```
mini-services/core-engine/
├── main.py                         # FastAPI app entry point
├── config.py                       # Pydantic Settings (env vars)
├── database.py                     # SQLAlchemy async engine & session
├── storage.py                      # S3 / MinIO object storage client
├── schemas.py                      # Pydantic request/response models
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── models/
│   ├── __init__.py
│   └── orm_models.py               # SQLAlchemy ORM tables
├── services/
│   ├── __init__.py
│   ├── data_service.py             # DuckDB + Polars data engine
│   ├── ml_service.py               # AutoML (sklearn + LightGBM + XGBoost + MLflow)
│   ├── drift_service.py            # PSI drift calculation
│   └── code_export_service.py     # Python script generation
└── routers/
    ├── __init__.py
    ├── datasets.py                  # Upload, profile, clean, preview, download
    ├── training.py                  # AutoML training runs
    ├── inference.py                 # Deploy, predict, drift
    └── export.py                    # Python code export
```
