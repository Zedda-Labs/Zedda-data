# AutoSage Data — Open-Source Data Intelligence & MLOps Platform

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**AutoSage Data** is an open-source, end-to-end **Data Intelligence & MLOps Workbench** — covering dataset ingestion, profiling, cleaning, feature engineering, EDA, zero-leakage AutoML, explainability, versioned REST deployment, and PSI drift monitoring.

---

## Repository Structure

```text
AutoSage-data/
├── apps/
│   └── web/                    # Next.js 16 + React 19 + Tailwind + shadcn/ui Workspace
├── services/
│   ├── core-engine/            # FastAPI + Polars + DuckDB + Scikit-Learn / LightGBM / XGBoost
│   └── ml-worker/              # (Roadmap) Async Workers for Deep Learning & Computer Vision (CV)
├── packages/
│   └── sdk-python/             # (Roadmap) Developer Python SDK (predict, feedback, experiment tracking)
├── docs/
│   └── ARCHITECTURE.md         # System architecture & open-source roadmap
├── docker-compose.yml          # Containerized local orchestration
└── README.md
```

---

## Current Core Modules (10-Stage Lifecycle)

1. **Source** — Upload CSV, Excel, Parquet, or JSON datasets (or test built-in samples).
2. **Profile** — Automated schema inference, quality scoring, missingness & correlation checks.
3. **Refine** — Interactive and auto-generated cleaning pipeline with audit log.
4. **Compose** — Feature engineering step builder.
5. **Discover** — Exploratory Data Analysis (distributions, categoricals, correlations, time series).
6. **Train** — Zero-leakage `Pipeline` AutoML across Scikit-Learn, LightGBM, XGBoost, and K-Means.
7. **Interpret** — Feature importance, ROC/PR curves, confusion matrices, and residuals.
8. **Deploy** — Versioned REST endpoints (`/api/v1/predict/{id}`) with API key authentication & standalone Python script export.
9. **Monitor** — Population Stability Index (PSI) feature & prediction drift detection.
10. **Evolve** — Continuous retraining workflows.

---

## Quick Start (Local Development)

### 1. Start Python Core Engine (`services/core-engine`)

```bash
cd services/core-engine
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload --port 8000
```

API docs available at `http://localhost:8000/docs`.

### 2. Start Next.js Web App (`apps/web`)

```bash
cd apps/web
cp .env.example .env.local
pnpm install
pnpm dev
```

Open `http://localhost:3000`.

### Or Run via Docker Compose

```bash
docker compose up --build
```

---

## Planned Open-Source Roadmap

- [ ] Power BI-style customizable analytics canvas (drag-and-drop widgets, DuckDB slicers, ECharts)
- [ ] Model Registry & Governance (`Draft -> Staging -> Production` promotion gates + Audit log)
- [ ] Official Python Developer SDK (`pip install autosage`) for inference, feedback & run tracking
- [ ] Async Deep Learning & Computer Vision (`PyTorch` / `YOLO` / `ONNX`) worker profile

---

## License

MIT License — see [LICENSE](LICENSE).
