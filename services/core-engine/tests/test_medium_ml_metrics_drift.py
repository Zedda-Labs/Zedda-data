"""Regression tests for ML-03: real IoU mAP@0.50, YOLO class ID validation, and un-diluted drift severity."""

from __future__ import annotations

import io
import zipfile

import pytest
import torch
from PIL import Image

from services import cv_service, drift_service


def test_ml03_yolo_rejects_invalid_and_negative_class_ids():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("classes.txt", "cat\ndog\n")
        for idx in range(4):
            ibuf = io.BytesIO()
            Image.new("RGB", (32, 32), color=(100, 100, 100)).save(ibuf, format="PNG")
            zf.writestr(f"images/img{idx}.png", ibuf.getvalue())
            cid = -1 if idx == 0 else 0
            zf.writestr(f"labels/img{idx}.txt", f"{cid} 0.5 0.5 0.3 0.3\n")

    with pytest.raises(ValueError, match="negative YOLO class ID"):
        cv_service.profile_vision_zip(buf.getvalue(), task_type="object_detection")

    # Out-of-range class_id exceeding classes.txt length must fail loudly
    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, "w") as zf:
        zf.writestr("classes.txt", "cat\ndog\n")
        for idx in range(4):
            ibuf = io.BytesIO()
            Image.new("RGB", (32, 32), color=(100, 100, 100)).save(ibuf, format="PNG")
            zf.writestr(f"images/img{idx}.png", ibuf.getvalue())
            cid = 5 if idx == 1 else 1
            zf.writestr(f"labels/img{idx}.txt", f"{cid} 0.5 0.5 0.3 0.3\n")

    with pytest.raises(ValueError, match="exceeds classes.txt length"):
        cv_service.profile_vision_zip(buf2.getvalue(), task_type="object_detection")


def test_ml03_real_detection_map50_reflects_localization_accuracy():
    grid = 4
    num_classes = 2
    gt_boxes = [[(0, 0.375, 0.375, 0.25, 0.25)]]  # exact center of cell (gx=1, gy=1)

    # Perfect prediction tensor matching GT box at (gy=1, gx=1)
    good_pred = torch.full((1, grid, grid, 5 + num_classes), -10.0)
    good_pred[0, 1, 1, 0] = 6.0   # obj conf ~ 1.0
    good_pred[0, 1, 1, 1] = 0.0   # sigmoid(0)=0.5 -> cx = (1 + 0.5)/4 = 0.375
    good_pred[0, 1, 1, 2] = 0.0   # cy = 0.375
    good_pred[0, 1, 1, 3] = torch.logit(torch.tensor(0.25))
    good_pred[0, 1, 1, 4] = torch.logit(torch.tensor(0.25))
    good_pred[0, 1, 1, 5] = 8.0
    good_pred[0, 1, 1, 6] = -8.0

    good_metrics = cv_service._compute_detection_map50(good_pred, gt_boxes, num_classes=num_classes, grid_size=grid)
    assert good_metrics["mAP_50"] >= 0.99
    assert good_metrics["meanIoU"] >= 0.95

    # Right class in wrong cell (gx=3, gy=3 -> far away zero IoU!) must yield mAP_50 == 0.0 (not inflated!)
    bad_box_pred = torch.full((1, grid, grid, 5 + num_classes), -10.0)
    bad_box_pred[0, 3, 3, 0] = 6.0
    bad_box_pred[0, 3, 3, 1] = 0.0
    bad_box_pred[0, 3, 3, 2] = 0.0
    bad_box_pred[0, 3, 3, 3] = torch.logit(torch.tensor(0.25))
    bad_box_pred[0, 3, 3, 4] = torch.logit(torch.tensor(0.25))
    bad_box_pred[0, 3, 3, 5] = 8.0
    bad_box_pred[0, 3, 3, 6] = -8.0

    bad_metrics = cv_service._compute_detection_map50(bad_box_pred, gt_boxes, num_classes=num_classes, grid_size=grid)
    assert bad_metrics["mAP_50"] == 0.0
    assert bad_metrics["meanIoU"] == 0.0


def test_ml03_drift_single_feature_spike_not_diluted_and_legacy_strings_safe():
    # 9 stable features + 1 severely drifted feature + 1 legacy list of string labels
    feat_cols = [f"stable_{i}" for i in range(9)] + ["spiked_num", "legacy_cat"]
    baseline = {f"stable_{i}": [float(x % 10) for x in range(100)] for i in range(9)}
    baseline["spiked_num"] = [1.0 + (x * 0.1) for x in range(100)]
    baseline["legacy_cat"] = ["red", "green", "blue"] * 30

    logs = []
    for i in range(40):
        row = {f"stable_{j}": float(i % 10) for j in range(9)}
        row["spiked_num"] = 5000.0 + i * 10.0
        row["legacy_cat"] = "purple_shifted"
        logs.append({"input_json": row, "output_json": {"prediction": "ok"}})

    rep = drift_service.compute_full_drift_report(baseline, logs, feat_cols)
    assert rep["driftLevel"] == "high"
    assert rep["maxFeaturePsi"] > 0.25
    assert rep["overallDriftScore"] >= 0.25
    assert rep["driftedFeatureCount"] >= 2
    assert "spiked_num" in rep["driftedFeatures"]
    assert "legacy_cat" in rep["driftedFeatures"]
    assert rep["meanFeaturePsi"] < rep["maxFeaturePsi"]
