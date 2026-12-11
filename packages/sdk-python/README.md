# AutoSage Python Developer SDK (`autosage`)

Official developer client for **AutoSage Data** — connect production applications, custom PyTorch/Scikit-Learn training scripts, Computer Vision detectors, and Governance workflows directly to Core Engine.

## Installation

```bash
pip install -e packages/sdk-python
```

## Quick Start: Inference & Ground-Truth Feedback

```python
from autosage import AutoSageClient

client = AutoSageClient(
    base_url="http://localhost:8000",
    api_key="sec_live_...",
    project_id="your-project-id",
)

# 1. Stage-routed prediction (automatically tracks active Production Champion)
result = client.predict(
    model="ChurnChampion",
    stage="production",
    inputs={"age": 34, "tenure": 18, "monthly_spend": 72.5},
)
print(result.prediction, result.probability)

# 2. Record ground truth later to compute live production accuracy
client.log_feedback(
    deployment_id=result.deployment_id,
    prediction_id=result.prediction_id,
    actual=result.prediction,
)
```

## Custom PyTorch / Scikit-Learn Experiment Tracking

```python
with client.start_run("custom-resnet", framework="pytorch", params={"lr": 0.001}) as run:
    run.log_epoch(1, train_loss=0.45, val_loss=0.38, val_metric=0.84)
    run.log_metrics({"accuracy": 0.91, "f1": 0.90})
    run.log_artifact("model.pt", artifact_format="torch_state")
    run.finish(register_as="CustomVisionNet", stage="staging")
```
