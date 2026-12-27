# AutoSage Data — Enterprise Data Intelligence, MLOps & AI Command Center

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**AutoSage Data** is an end-to-end, multi-tenant **Data Intelligence, AutoML, Deep Learning, Computer Vision & LLM Ops Platform** — covering ingestion (local files + live Postgres/MySQL/S3/HTTP connectors), profiling, cleaning, feature engineering, PowerBI-style analytics, zero-leakage AutoML with Optuna HPO & MLflow, PyTorch Tabular MLP & Vision (CNN / ResNet18 / MobileNetV3 / YOLO Object Detection), ONNX runtime export, Model Governance & Registry, PSI drift monitoring with automated scheduled retraining, and unified LLM Ops with Cost Intelligence & AI Security Guardrails.

---

## Repository Structure

```text
Zedda-data/
├── apps/
│   └── web/                    # Next.js 16 + React 19 + Tailwind + shadcn/ui Workspace
├── services/
│   ├── core-engine/            # FastAPI + Polars + DuckDB + Sklearn/LGBM/XGB/PyTorch/ONNX + Alembic
│   └── ml-worker/              # Out-of-process Redis queue consumer & recurring drift/retrain scheduler
├── packages/
│   └── sdk-python/             # Official `autosage` Python SDK (predict, predict_boxes, feedback, tracking, llm_chat)
├── docs/
│   └── ARCHITECTURE.md         # System architecture & service topology
├── docker-compose.yml          # PostgreSQL + MinIO + Redis + Core Engine + ML Worker + Web
└── README.md
```

---

## Core Capabilities

### 10-Stage Data & MLOps Lifecycle
1. **Source** — Upload CSV, Excel, Parquet, JSON, Labeled Image / YOLO Object Detection `.zip`, or connect live **PostgreSQL, MySQL, SQLite, S3 Parquet, and HTTP CSV** sources with Fernet-encrypted credentials and multi-table Relational Joins.
2. **Profile** — Automated schema inference, quality scoring, missingness & correlation checks via DuckDB & Polars.
3. **Refine** — Interactive and auto-generated cleaning pipeline with full audit log.
4. **Compose** — Feature engineering step builder (`bin_numeric`, `one_hot_encode`, `log_transform`, interactions, date parts).
5. **Discover & BI Studio** — Exploratory Data Analysis + PowerBI-style customizable analytics canvas (KPI cards, bar/line/donut/scatter/table widgets, DuckDB slicers, persistent dashboards).
6. **Train** — Zero-leakage `Pipeline` AutoML across Scikit-Learn, LightGBM, XGBoost, PyTorch Tabular MLP, **Optuna Bayesian HPO**, **MLflow tracking**, and **Computer Vision** (`CompactVisionCNN`, `ResNet-18`, `MobileNetV3-Small`, and **YOLO Grid Object Detection**).
7. **Interpret** — Permutation importance, SHAP explanations, ROC/PR curves, confusion matrices, residuals, and training epoch curves.
8. **Deploy & Export** — Versioned REST endpoints (`/api/v1/predict/{id}`, `/api/v1/vision/predict/{id}` with bounding-box overlays), API key auth, standalone Python pipeline export, and **ONNX Runtime bundle export** (`.onnx`).
9. **Monitor** — Population Stability Index (PSI) + 2-sample KS feature & prediction drift detection.
10. **Evolve & Governance** — Model Registry (`Draft -> Staging -> Production -> Archived`), reviewer approval & overfit gates, RBAC enforcement, rollback, audit logs, and **automated recurring drift-triggered retraining**.

### Enterprise SaaS & AI Command Center
- **Multi-Tenant Auth & RBAC**: JWT authentication, personal API key rotation, Organizations & member invites/switching, role-based permissions (`admin`, `data_scientist`, `analyst`, `viewer`).
- **SaaS Plans & Metering**: `Free`, `Pro`, and `Enterprise` tiers with monthly usage ledgering (rows ingested, training runs/minutes, predictions, BI queries, active deployments) and Stripe/LemonSqueezy billing webhook hooks.
- **LLM Ops Gateway & Cost Intelligence**: OpenAI-compatible `/api/v1/llm/chat/completions` proxy across OpenAI, Anthropic, Gemini, Groq, and Ollama with per-org encrypted keys, pricing registry, token/USD spend analytics, and monthly budget hard-caps.
- **AI Security & Evaluation Suite**: Pre-flight PII redaction (email, phone, credit card, SSN, Aadhaar) & prompt-injection/jailbreak blocking logged to `GovernanceAuditLog`, plus batch Prompt/RAG evaluation (`exact_match`, TF-IDF cosine similarity, p95 latency, cost).

---

## Quick Start

### Zero-Ops Local CLI (`zedda start`)

Run AutoSage Data locally without Docker, Postgres, Redis, or MinIO (uses embedded SQLite, DuckDB federation, inline worker, and the static Studio bundle when staged):

```bash
pip install -e packages/zedda-data
zedda info
zedda start
```

To rebuild and stage the embedded Studio UI for the CLI package:

```bash
cd apps/web
pnpm run build:export
cd ../..
python packages/zedda-data/build_bundle.py
```

### Docker Compose (Full Production Stack: Postgres + MinIO + Redis + Core Engine + ML Worker + Web)

```bash
docker compose up --build
```

### Local Development

1. **Core Engine (`services/core-engine`)**:
```bash
cd services/core-engine
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
cp .env.example .env
alembic upgrade head
uvicorn main:app --reload --port 8000
```
API docs: `http://localhost:8000/docs`.

2. **ML Worker (`services/ml-worker`)** *(optional when `WORKER_MODE=redis`)*:
```bash
cd services/ml-worker
python worker.py
```

3. **Python SDK (`packages/sdk-python`)**:
```bash
pip install -e packages/sdk-python
```

4. **Web App (`apps/web`)**:
```bash
cd apps/web
pnpm install
pnpm dev
```
Open `http://localhost:3000`.

Type generation, TypeScript checks, linting, and static Studio export:
```bash
pnpm run typecheck
pnpm run lint
pnpm run build:export
```

---

## License

MIT License — see [LICENSE](LICENSE).
