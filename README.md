# AutoSage Data

AutoSage Data is an open-source workspace for turning a table into a model you can call. It’s built around a question that matters long after training finishes: **which data and model produced this prediction?** A project keeps dataset snapshots, training runs, model artifacts, deployments, and prediction logs together so you can follow that question back to its source.

[Run Studio locally](#run-studio-locally) · [Make your first prediction](#make-your-first-prediction) · [Use the Python SDK](#call-the-same-model-from-python) · [Explore the code](#explore-the-code)

## Run Studio locally

The local launcher is called **`zedda`**. It serves the web workspace and FastAPI engine on one port, uses SQLite for project metadata, and runs training jobs locally.

Start in the repository root. The project’s CI uses Python 3.12, Node.js 22, and pnpm 10. Create a virtual environment so Studio and the prediction client use the same Python installation.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
. .venv/bin/activate
```

With the environment active, build and start Studio from the repository root.

```sh
pnpm --dir apps/web install --frozen-lockfile
pnpm --dir apps/web run build:export
python packages/zedda-data/build_bundle.py
python -m pip install ./packages/zedda-data
zedda start --open
```

If you already have the bundled `zedda-data` package installed, start at `zedda start --open`. Open [Studio](http://127.0.0.1:8000) or check the [engine health endpoint](http://127.0.0.1:8000/health). The default data directory is `~/.zedda`. Run `zedda info` to inspect your paths and installed extras. To keep a demo separate from other projects, start it with `zedda start --data-dir ./demo-data --open`.

## Make your first prediction

Use the included [passenger dataset](examples/passengers.csv). It has 60 records and four columns. The task is to predict `survived` from `age`, `fare`, and `segment`. Its small size makes it easy to inspect every step.

1. **Import the file.** From **Overview**, select **New dataset project**. In **Data sources → Upload file**, choose `passengers.csv`, review the filename and destination, then select **Import file**.
2. **Inspect the data.** Open **Profile** and check the row count, column types, and target values. For this example, `survived` contains class labels. Use **Refine** or **Compose** when your own data needs cleaning or new features.
3. **Train and compare.** In **Train**, select `survived` as the target and **Classification** as the problem type. Clear **Include PyTorch Neural Network** for the base install. Select **Start AutoML + DL**. When the run finishes, compare cross-validation and held-out test scores before choosing a model.
4. **Deploy to staging.** In **Deploy**, select a trained model, choose **Staging**, and select **Deploy to staging**. The deployment gets its own ID and API key.
5. **Send one new passenger.** Open **Test Endpoint**, enter the features below, and select **Send Prediction Request**. The response contains the predicted class. Open **Prediction Logs** to find the request you just made.

```json
{"age": 30, "fare": 45, "segment": "std"}
```

**Starting from a database?** In **Data sources → Database or cloud**, test and save a connection, choose a table or read-only query, then select **Preview rows**. Review the sample and destination before choosing **Import snapshot**. This creates a point-in-time dataset for the project. PostgreSQL, MySQL, and MongoDB drivers are available in the `connectors` extra. For SQLite, configure `SQLITE_CONNECTOR_ALLOWED_DIR` to point to the directory containing your source database.

## Call the same model from Python

The bundled package includes the `autosage` SDK. For a client-only environment, install it from the repository root with `python -m pip install ./packages/sdk-python`.

Leave Studio running. Open a second terminal in the repository root and activate the same virtual environment there. Under **Deploy → cURL / API Key**, copy the ID after `/predict/` in the URL and the key shown for that deployment. Replace the two placeholders below in your shell.

```powershell
# Windows PowerShell
$env:AUTOSAGE_DEPLOYMENT_ID = "<deployment-id>"
$env:AUTOSAGE_API_KEY = "<deployment-key>"
```

```sh
# macOS or Linux
export AUTOSAGE_DEPLOYMENT_ID="<deployment-id>"
export AUTOSAGE_API_KEY="<deployment-key>"
```

Save the following as `predict_passenger.py` and run `python predict_passenger.py` in that terminal. The first value printed is the predicted class for the same passenger you sent through **Test Endpoint**. The second is the latency in milliseconds.

```python
import os
from autosage import AutoSageClient

with AutoSageClient(
    base_url="http://127.0.0.1:8000",
    api_key=os.environ["AUTOSAGE_API_KEY"],
) as client:
    result = client.predict(
        {"age": 30, "fare": 45, "segment": "std"},
        deployment_id=os.environ["AUTOSAGE_DEPLOYMENT_ID"],
    )
    print(result.prediction, result.latency_ms)
```

## Where to go next

| When you need to… | Open… |
| --- | --- |
| Explore a dataset or combine tables | **Discover** for charts and reports, or the join builder in **Data sources** |
| Understand a trained model | **Interpret** for feature importance and model explanations |
| Investigate a deployed model | **Monitor** for drift reports, or **Lineage** to inspect the project’s history |
| Train on images | **Data sources → Image archive** for a class-organized ZIP or a built-in vision sample. Install the `dl` extra for PyTorch workflows. |
| Operate language models | **LLM Ops** for provider configuration, usage, and costs |

## Run the multi-service stack

Use Docker Compose when you want PostgreSQL metadata, MinIO object storage, and a Redis-backed training worker. The web app and API run as separate services in this configuration.

1. Copy [`.env.example`](.env.example) to `.env` in the repository root. Replace every required placeholder, including the three distinct application keys and the PostgreSQL, MinIO, and Redis passwords. The template includes key-generation commands.
2. Run `docker compose up --build -d`, then `docker compose ps` to check service health.
3. Open [the Compose workspace](http://localhost:3000) and sign in or create an account. The [API health endpoint](http://localhost:8000/health) is on port 8000. To stop the stack and retain its named volumes, run `docker compose down`.

## Explore the code

| Path | What lives there |
| --- | --- |
| [`apps/web`](apps/web) | Next.js workspace, stage navigation, dataset previews, training results, and deployment controls |
| [`services/core-engine`](services/core-engine) | FastAPI routes, Polars and DuckDB data processing, model fitting, and prediction serving |
| [`services/ml-worker`](services/ml-worker) | Redis job consumption and scheduled retraining |
| [`packages/zedda-data`](packages/zedda-data) | Local launcher and bundling of the web export, engine, and SDK |
| [`packages/sdk-python`](packages/sdk-python) | Python client for predictions, experiment tracking, and model registry access |

Licensed under the [MIT License](LICENSE).
