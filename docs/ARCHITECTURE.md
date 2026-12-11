# AutoSage Data — Architecture Overview

## Structure

- **`apps/web`**: Next.js App Router frontend for the 10-stage Data Intelligence & MLOps workflow, EDA visualizations, model comparison, deployment testing, and Cortex AI insights/chat.
- **`services/core-engine`**: FastAPI backend powered by Polars, DuckDB, Scikit-Learn, LightGBM, and XGBoost. Handles dataset ingestion, profiling, cleaning pipelines, AutoML training, serialized `.joblib` REST inference, PSI drift calculation, and standalone Python pipeline code export.
- **`services/ml-worker`**: Planned async compute worker tier for heavy AutoML, Deep Learning, and Computer Vision workloads.
- **`packages/sdk-python`**: Planned Python SDK for connecting application code to deployed models and experiment tracking.
