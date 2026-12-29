# AutoSage Data CLI (`zedda-data`)

One-command local MLOps Studio, Universal Cross-DB DuckDB Federation, Feature Store, AutoML Engine, and Developer SDK.

Zero Docker, PostgreSQL, Redis, MinIO, or Node.js required.

## Quickstart

```bash
pip install zedda-data
zedda start
```

Your browser opens to **http://127.0.0.1:8000** backed by embedded SQLite + DuckDB + local disk storage in `~/.zedda`.

### Optional Extras

- `pip install "zedda-data[dl]"` — PyTorch Tabular/Vision (CNN, ResNet18, MobileNetV3, YOLO), Optuna HPO, SHAP, and MLflow
- `pip install "zedda-data[connectors]"` — PostgreSQL (`psycopg2`), MySQL (`pymysql`), and MongoDB (`pymongo`) drivers
- `pip install "zedda-data[full]"` — Everything included

## CLI Commands

```bash
zedda start                  # Start Studio + API on http://127.0.0.1:8000 and open browser
zedda start --port 9000      # Custom port
zedda start --no-browser     # Headless server mode
zedda start --data-dir ./db  # Custom SQLite + artifact directory
zedda info                   # Show active data directory, bundle status, and optional extras
zedda version                # Print installed zedda-data version
```

## Python SDK

```python
from zedda_data import UnifiedClient, pipeline, step
# Or: from autosage import UnifiedClient

client = UnifiedClient(base_url="http://127.0.0.1:8000", project_id="default")
```
