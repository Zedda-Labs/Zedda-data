"""
AutoSage Core Engine — Computer Vision Service (Task 4.1)
Supports:
- Image Classification: CompactVisionCNN, ResNet-18 Transfer Learning, MobileNetV3-Small Transfer Learning
- Object Detection: YOLO-format bounding-box ZIP ingestion, CompactYOLODetector training, and box inference
"""

import base64
import io
import logging
import random
import time
import uuid
import zipfile
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = 25_000_000  # Guard against image decompression bombs (SEC-16)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset, DataLoader
import torchvision.models as tv_models

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class CompactVisionCNN(nn.Module):
    """Lightweight GroupNorm CNN suitable for both CPU training and batch_size >= 1 stability."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _build_classification_backbone(architecture: str, num_classes: int, pretrained: bool = True) -> Tuple[nn.Module, bool, Optional[str]]:
    if architecture == "resnet18":
        used_pretrained = False
        warning_msg: Optional[str] = None
        if pretrained:
            try:
                model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
                used_pretrained = True
            except Exception as e:
                model = tv_models.resnet18(weights=None)
                warning_msg = f"ResNet18 pretrained weights unavailable ({e}); initialized from scratch."
                logger.warning(warning_msg)
        else:
            model = tv_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, used_pretrained, warning_msg

    if architecture == "mobilenet_v3_small":
        used_pretrained = False
        warning_msg = None
        if pretrained:
            try:
                model = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT)
                used_pretrained = True
            except Exception as e:
                model = tv_models.mobilenet_v3_small(weights=None)
                warning_msg = f"MobileNetV3 pretrained weights unavailable ({e}); initialized from scratch."
                logger.warning(warning_msg)
        else:
            model = tv_models.mobilenet_v3_small(weights=None)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model, used_pretrained, warning_msg

    return CompactVisionCNN(num_classes=num_classes), False, None


class CompactYOLODetector(nn.Module):
    """
    Lightweight grid-based YOLO-style object detector (S x S grid).
    Output per cell: [obj_logit, cx_offset, cy_offset, w_frac, h_frac, class_logits...]
    """

    def __init__(self, num_classes: int, grid_size: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.GroupNorm(4, 48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, kernel_size=3, padding=1),
            nn.GroupNorm(4, 64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((grid_size, grid_size)),
        )
        self.head = nn.Conv2d(64, 5 + num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        out = self.head(feat)  # (B, 5+C, S, S)
        return out.permute(0, 2, 3, 1).contiguous()  # (B, S, S, 5+C)


class _InMemoryImageDataset(TorchDataset):
    def __init__(self, tensors: List[torch.Tensor], labels: List[int], augment: bool = False):
        self.tensors = tensors
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x = self.tensors[idx]
        if self.augment and torch.rand(1).item() > 0.5:
            x = torch.flip(x, dims=[2])
        return x, self.labels[idx]


_VISION_ZIP_ALLOWED_EXTS = IMAGE_EXTENSIONS | {".txt", ".yaml", ".yml", ".json"}


def _inspect_vision_zip_single_pass(
    zip_bytes: bytes,
) -> Tuple[List[Dict[str, Any]], List[str], List[Tuple[str, str, bytes, Tuple[int, int]]]]:
    """Parse a Vision ZIP once to collect both YOLO annotations and subfolder classification images."""
    from services import upload_security

    images: Dict[str, Tuple[str, bytes, Tuple[int, int]]] = {}
    labels: Dict[str, List[Tuple[int, float, float, float, float]]] = {}
    class_names: List[str] = []
    cls_entries: List[Tuple[str, str, bytes, Tuple[int, int]]] = []

    safe_files = upload_security.safe_iter_zip_entries(
        zip_bytes,
        max_entries=5000,
        max_file_bytes=20 * 1024 * 1024,
        max_total_uncompressed_bytes=200 * 1024 * 1024,
        max_compression_ratio=100.0,
        allowed_extensions=_VISION_ZIP_ALLOWED_EXTS,
    )
    for parts, fname, raw in safe_files:
        lower = fname.lower()
        if lower == "classes.txt":
            class_names = [line.strip() for line in raw.decode("utf-8", errors="ignore").splitlines() if line.strip()]
            continue

        ext = "." + lower.rsplit(".", 1)[-1] if "." in lower else ""
        stem = fname.rsplit(".", 1)[0] if "." in fname else fname
        if ext in IMAGE_EXTENSIONS:
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    size = im.convert("RGB").size
            except Exception:
                continue
            images[stem] = (fname, raw, size)
            if len(parts) >= 2:
                cls_entries.append((parts[-2].strip(), fname, raw, size))
        elif ext == ".txt" and ("labels" in [p.lower() for p in parts] or len(parts) >= 2):
            boxes = []
            for line in raw.decode("utf-8", errors="ignore").splitlines():
                toks = line.strip().split()
                if len(toks) >= 5:
                    try:
                        cid = int(float(toks[0]))
                        cx, cy, w, h = (float(toks[1]), float(toks[2]), float(toks[3]), float(toks[4]))
                    except ValueError as exc:
                        raise ValueError(f"Malformed YOLO annotation line in '{fname}': {line!r}") from exc
                    if cid < 0:
                        raise ValueError(f"Invalid negative YOLO class ID {cid} in '{fname}'")
                    boxes.append((cid, cx, cy, w, h))
            if boxes:
                labels[stem] = boxes

    yolo_items: List[Dict[str, Any]] = []
    max_cid = -1
    has_explicit_classes = bool(class_names)
    for stem, (fname, raw, size) in images.items():
        if stem in labels:
            for cid, *_ in labels[stem]:
                max_cid = max(max_cid, cid)
                if has_explicit_classes and cid >= len(class_names):
                    raise ValueError(
                        f"YOLO class ID {cid} in label '{stem}' exceeds classes.txt length ({len(class_names)})"
                    )
            yolo_items.append({"stem": stem, "filename": fname, "bytes": raw, "size": size, "boxes": labels[stem]})

    if not has_explicit_classes and max_cid >= 0:
        class_names = [f"object_{i}" for i in range(max_cid + 1)]

    return yolo_items, class_names, cls_entries


def _extract_class_and_bytes(zip_bytes: bytes) -> List[Tuple[str, str, bytes, Tuple[int, int]]]:
    _, _, cls_entries = _inspect_vision_zip_single_pass(zip_bytes)
    return cls_entries


def _extract_yolo_dataset(zip_bytes: bytes) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Parse a YOLO-format bounding-box ZIP:
    - images/<stem>.png + labels/<stem>.txt (each line: `class_id cx cy w h` normalized 0..1)
    - optional classes.txt
    """
    yolo_items, class_names, _ = _inspect_vision_zip_single_pass(zip_bytes)
    return yolo_items, class_names


def _encode_thumbnail_data_url(raw_bytes: bytes, thumb_size: int = 72) -> str:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((thumb_size, thumb_size))
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def profile_vision_zip(zip_bytes: bytes, task_type: Optional[str] = None) -> Dict[str, Any]:
    """Validate and profile either a labeled classification ZIP or YOLO bounding-box ZIP."""
    yolo_items, yolo_classes, cls_entries = _inspect_vision_zip_single_pass(zip_bytes)
    if task_type == "object_detection" or (task_type is None and len(yolo_items) >= 4):
        if len(yolo_items) < 4:
            raise ValueError("YOLO detection ZIP must contain at least 4 annotated images (images/*.png + labels/*.txt).")
        counts: Counter = Counter()
        widths, heights = [], []
        total_boxes = 0
        for item in yolo_items:
            widths.append(item["size"][0])
            heights.append(item["size"][1])
            for cid, *_ in item["boxes"]:
                cname = yolo_classes[cid] if cid < len(yolo_classes) else f"object_{cid}"
                counts[cname] += 1
                total_boxes += 1

        thumbnails = [
            {
                "className": yolo_classes[item["boxes"][0][0]] if item["boxes"][0][0] < len(yolo_classes) else "object",
                "filename": item["filename"],
                "width": item["size"][0],
                "height": item["size"][1],
                "boxCount": len(item["boxes"]),
                "thumbnailDataUrl": _encode_thumbnail_data_url(item["bytes"]),
            }
            for item in yolo_items[:12]
        ]
        return {
            "modality": "vision",
            "taskType": "object_detection",
            "totalImages": len(yolo_items),
            "totalBoxes": total_boxes,
            "numClasses": len(yolo_classes),
            "classes": yolo_classes,
            "classCounts": {c: int(counts.get(c, 0)) for c in yolo_classes},
            "avgWidth": round(float(np.mean(widths)), 1),
            "avgHeight": round(float(np.mean(heights)), 1),
            "thumbnails": thumbnails,
            "qualityScore": 98.0,
        }

    entries = cls_entries
    if len(entries) < 6:
        raise ValueError(
            "Image ZIP must contain at least 6 valid images organized in labeled subfolders (e.g. class_a/img1.png)."
        )

    counts = Counter(c for c, _, _, _ in entries)
    if len(counts) < 2:
        raise ValueError("Image dataset must contain at least 2 distinct class folders.")

    widths = [sz[0] for _, _, _, sz in entries]
    heights = [sz[1] for _, _, _, sz in entries]

    thumbnails = []
    by_class: Dict[str, List[Tuple[str, str, bytes, Tuple[int, int]]]] = {}
    for item in entries:
        by_class.setdefault(item[0], []).append(item)

    class_names = sorted(counts.keys())
    idx = 0
    while len(thumbnails) < min(12, len(entries)):
        progressed = False
        for cname in class_names:
            bucket = by_class[cname]
            if idx < len(bucket) and len(thumbnails) < 12:
                c, fname, raw, sz = bucket[idx]
                thumbnails.append({
                    "className": c,
                    "filename": fname,
                    "width": sz[0],
                    "height": sz[1],
                    "thumbnailDataUrl": _encode_thumbnail_data_url(raw),
                })
                progressed = True
        if not progressed:
            break
        idx += 1

    return {
        "modality": "vision",
        "taskType": "classification",
        "totalImages": len(entries),
        "numClasses": len(class_names),
        "classes": class_names,
        "classCounts": {c: int(counts[c]) for c in class_names},
        "avgWidth": round(float(np.mean(widths)), 1),
        "avgHeight": round(float(np.mean(heights)), 1),
        "thumbnails": thumbnails,
        "qualityScore": 100.0 if min(counts.values()) >= 3 else 78.0,
    }


def generate_synthetic_vision_zip(samples_per_class: int = 16, image_size: int = 48) -> bytes:
    """Create a deterministic 3-class industrial inspection ZIP dataset for quick Vision testing."""
    rng = random.Random(42)
    buf = io.BytesIO()
    classes = ["clean_surface", "scratch_defect", "spot_defect"]

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cname in classes:
            for i in range(samples_per_class):
                base_r = rng.randint(195, 225)
                base_g = rng.randint(200, 230)
                base_b = rng.randint(205, 235)
                img = Image.new("RGB", (image_size, image_size), color=(base_r, base_g, base_b))
                draw = ImageDraw.Draw(img)

                if cname == "scratch_defect":
                    y0 = rng.randint(4, image_size - 6)
                    y1 = max(2, min(image_size - 3, y0 + rng.randint(-12, 12)))
                    draw.line([(2, y0), (image_size - 3, y1)], fill=(195, 35, 35), width=rng.randint(2, 3))
                elif cname == "spot_defect":
                    cx = rng.randint(10, image_size - 10)
                    cy = rng.randint(10, image_size - 10)
                    r = rng.randint(5, 9)
                    draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=(35, 55, 165))
                else:
                    draw.rectangle([(4, 4), (image_size - 5, image_size - 5)], outline=(170, 210, 180), width=1)

                out = io.BytesIO()
                img.save(out, format="PNG")
                zf.writestr(f"{cname}/sample_{i:03d}.png", out.getvalue())

    return buf.getvalue()


def generate_synthetic_detection_zip(num_images: int = 24, image_size: int = 64) -> bytes:
    """Create a synthetic YOLO-format object detection ZIP (`images/` + `labels/` + `classes.txt`)."""
    rng = random.Random(42)
    buf = io.BytesIO()
    classes = ["scratch_defect", "spot_defect"]

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("classes.txt", "\n".join(classes) + "\n")
        for i in range(num_images):
            img = Image.new("RGB", (image_size, image_size), color=(215, 220, 226))
            draw = ImageDraw.Draw(img)
            cid = i % 2
            bw = rng.randint(14, 24)
            bh = rng.randint(14, 24)
            x1 = rng.randint(6, image_size - bw - 6)
            y1 = rng.randint(6, image_size - bh - 6)
            x2 = x1 + bw
            y2 = y1 + bh

            if cid == 0:
                draw.rectangle([(x1, y1), (x2, y2)], fill=(205, 50, 50), outline=(140, 20, 20), width=2)
            else:
                draw.ellipse([(x1, y1), (x2, y2)], fill=(35, 70, 190), outline=(20, 40, 130), width=2)

            cx = (x1 + x2) / (2.0 * image_size)
            cy = (y1 + y2) / (2.0 * image_size)
            wn = bw / float(image_size)
            hn = bh / float(image_size)

            out = io.BytesIO()
            img.save(out, format="PNG")
            zf.writestr(f"images/det_{i:03d}.png", out.getvalue())
            zf.writestr(f"labels/det_{i:03d}.txt", f"{cid} {cx:.4f} {cy:.4f} {wn:.4f} {hn:.4f}\n")

    return buf.getvalue()


def _pil_to_normalized_tensor(im: Image.Image, image_size: int) -> torch.Tensor:
    rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1))


def train_vision_cnn(
    zip_bytes: bytes,
    epochs: int = 12,
    image_size: int = 48,
    lr: float = 0.003,
    batch_size: int = 16,
    test_size: float = 0.2,
    random_state: int = 42,
    architecture: str = "compact_cnn",
    pretrained: bool = True,
    task_type: str = "classification",
) -> Dict[str, Any]:
    """Train CompactVisionCNN, ResNet-18, MobileNetV3-Small, or CompactYOLODetector."""
    if task_type == "object_detection" or architecture == "yolo_detector":
        return train_yolo_detector(
            zip_bytes=zip_bytes,
            epochs=epochs,
            image_size=max(64, image_size),
            lr=lr,
            batch_size=batch_size,
            test_size=test_size,
            random_state=random_state,
        )

    torch.manual_seed(int(random_state))
    np.random.seed(int(random_state))

    entries = _extract_class_and_bytes(zip_bytes)
    if len(entries) < 6:
        raise ValueError("Not enough valid images to train a Computer Vision classifier.")

    class_names = sorted(list({c for c, _, _, _ in entries}))
    if len(class_names) < 2:
        raise ValueError("Need at least 2 distinct image classes.")
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    effective_size = max(64, image_size) if architecture in ("resnet18", "mobilenet_v3_small") else image_size

    tensors: List[torch.Tensor] = []
    labels: List[int] = []
    for cname, _, raw, _ in entries:
        with Image.open(io.BytesIO(raw)) as im:
            tensors.append(_pil_to_normalized_tensor(im, effective_size))
        labels.append(class_to_idx[cname])

    indices = np.arange(len(tensors))
    min_cnt = min(Counter(labels).values())
    strat = labels if min_cnt >= 2 and int(round(len(labels) * test_size)) >= len(class_names) else None
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=random_state, stratify=strat)

    train_ds = _InMemoryImageDataset([tensors[i] for i in train_idx], [labels[i] for i in train_idx], augment=True)
    test_ds = _InMemoryImageDataset([tensors[i] for i in test_idx], [labels[i] for i in test_idx], augment=False)

    bs = max(2, min(int(batch_size), len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=max(2, len(test_ds)), shuffle=False)

    model, used_pretrained, pretrained_warning = _build_classification_backbone(
        architecture, num_classes=len(class_names), pretrained=pretrained
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    n_epochs = max(3, min(int(epochs), 50))

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            total_n += len(xb)

        train_loss = total_loss / max(total_n, 1)

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        val_preds: List[int] = []
        val_true: List[int] = []
        with torch.no_grad():
            for xb, yb in test_loader:
                logits = model(xb)
                vloss = criterion(logits, yb)
                val_loss_sum += float(vloss.item()) * len(xb)
                val_n += len(xb)
                val_preds.extend(logits.argmax(dim=1).tolist())
                val_true.extend(yb.tolist())

        val_acc = float(accuracy_score(val_true, val_preds)) if val_true else 0.0
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss_sum / max(val_n, 1), 5),
            "val_metric": round(val_acc, 4),
        })

    fit_time_ms = (time.perf_counter() - t0) * 1000

    model.eval()
    train_preds: List[int] = []
    train_true: List[int] = []
    with torch.no_grad():
        for xb, yb in DataLoader(train_ds, batch_size=64, shuffle=False):
            logits = model(xb)
            train_preds.extend(logits.argmax(dim=1).tolist())
            train_true.extend(yb.tolist())

    test_preds: List[int] = []
    test_true: List[int] = []
    test_confs: List[float] = []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb)
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            test_preds.extend(preds.tolist())
            test_true.extend(yb.tolist())
            test_confs.extend(confs.tolist())

    train_acc = float(accuracy_score(train_true, train_preds)) if train_true else 0.0
    test_acc = float(accuracy_score(test_true, test_preds)) if test_true else 0.0
    avg = "binary" if len(class_names) == 2 else "macro"
    metrics = {
        "accuracy": round(test_acc, 4),
        "precision": round(float(precision_score(test_true, test_preds, average=avg, zero_division=0)), 4),
        "recall": round(float(recall_score(test_true, test_preds, average=avg, zero_division=0)), 4),
        "f1": round(float(f1_score(test_true, test_preds, average=avg, zero_division=0)), 4),
    }

    cm = confusion_matrix(test_true, test_preds, labels=list(range(len(class_names))))
    explainability = {
        "modelId": "",
        "usedPretrainedWeights": used_pretrained,
        "pretrainedWarning": pretrained_warning,
        "featureImportance": [],
        "permutationImportance": [],
        "shapSummary": [],
        "confusionMatrix": {
            "labels": class_names,
            "matrix": [[int(v) for v in row] for row in cm.tolist()],
        },
        "predictionExamples": [
            {
                "input": {"sample_index": int(test_idx[i])},
                "prediction": class_names[test_preds[i]],
                "actual": class_names[test_true[i]],
                "confidence": round(float(test_confs[i]), 4),
                "thumbnailDataUrl": _encode_thumbnail_data_url(entries[int(test_idx[i])][2], thumb_size=96),
            }
            for i in range(min(8, len(test_preds)))
        ],
    }

    arch_display = {
        "compact_cnn": "CompactVisionCNN",
        "resnet18": "ResNet18 (Transfer Learning)",
        "mobilenet_v3_small": "MobileNetV3-Small (Transfer Learning)",
    }.get(architecture, "CompactVisionCNN")

    from services.artifact_security import sign_artifact_bytes

    clean_state = {k: v.detach().cpu() for k, v in model.cpu().state_dict().items()}
    ckpt_buf = io.BytesIO()
    torch.save({
        "state_dict": clean_state,
        "class_names": list(class_names),
        "image_size": int(effective_size),
        "architecture": str(architecture),
        "task_type": "classification",
    }, ckpt_buf)

    model_id = str(uuid.uuid4())
    explainability["modelId"] = model_id

    return {
        "id": model_id,
        "name": f"{arch_display} ({n_epochs}ep)",
        "algorithm": arch_display,
        "framework": "torchvision" if architecture in ("resnet18", "mobilenet_v3_small") else "pytorch",
        "problemType": "vision",
        "status": "trained",
        "metrics": metrics,
        "cvScore": round(test_acc, 4),
        "cvStd": 0.0,
        "trainScore": round(train_acc, 4),
        "testScore": round(test_acc, 4),
        "fitTimeMs": round(fit_time_ms, 2),
        "isBest": True,
        "isOverfit": (train_acc - test_acc) > 0.25,
        "isUnderfit": test_acc < 0.45 and train_acc < 0.55,
        "trainingHistory": history,
        "targetClasses": class_names,
        "explainability": explainability,
        "checkpointBytes": sign_artifact_bytes(ckpt_buf.getvalue()),
    }


def _compute_detection_map50(
    pred_tensor: torch.Tensor,
    gt_boxes_batch: List[List[Tuple[int, float, float, float, float]]],
    num_classes: int,
    grid_size: int,
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.05,
) -> Dict[str, float]:
    """Compute genuine IoU>=0.50 Average Precision (mAP@0.50), Precision, Recall, F1, and Mean IoU."""
    preds_by_cls: Dict[int, List[Tuple[float, int, List[float]]]] = {c: [] for c in range(num_classes)}
    gts_by_cls_img: Dict[int, Dict[int, List[List[float]]]] = {c: {} for c in range(num_classes)}
    total_gt_by_cls: Dict[int, int] = {c: 0 for c in range(num_classes)}

    for img_i, boxes in enumerate(gt_boxes_batch):
        for cid, cx, cy, w, h in boxes:
            if not (0 <= cid < num_classes):
                continue
            gt_xyxy = [
                max(0.0, cx - w / 2.0),
                max(0.0, cy - h / 2.0),
                min(1.0, cx + w / 2.0),
                min(1.0, cy + h / 2.0),
            ]
            gts_by_cls_img[cid].setdefault(img_i, []).append(gt_xyxy)
            total_gt_by_cls[cid] += 1

        out = pred_tensor[img_i]
        for gy in range(grid_size):
            for gx in range(grid_size):
                cell = out[gy, gx]
                obj_conf = float(torch.sigmoid(cell[0]).item())
                cls_probs = torch.softmax(cell[5:], dim=-1)
                cls_idx = int(cls_probs.argmax().item())
                score = obj_conf * float(cls_probs[cls_idx].item())
                if score < conf_threshold or cls_idx >= num_classes:
                    continue
                cx = (gx + float(torch.sigmoid(cell[1]).item())) / grid_size
                cy = (gy + float(torch.sigmoid(cell[2]).item())) / grid_size
                bw = max(0.02, min(1.0, float(torch.sigmoid(cell[3]).item())))
                bh = max(0.02, min(1.0, float(torch.sigmoid(cell[4]).item())))
                pred_xyxy = [
                    max(0.0, cx - bw / 2.0),
                    max(0.0, cy - bh / 2.0),
                    min(1.0, cx + bw / 2.0),
                    min(1.0, cy + bh / 2.0),
                ]
                preds_by_cls[cls_idx].append((score, img_i, pred_xyxy))

    class_aps: List[float] = []
    tp_total = 0
    fp_total = 0
    gt_total = sum(total_gt_by_cls.values())
    matched_ious: List[float] = []

    for cid in range(num_classes):
        n_gt = total_gt_by_cls[cid]
        if n_gt == 0:
            continue
        cls_preds = sorted(preds_by_cls[cid], key=lambda item: item[0], reverse=True)
        matched_flags: Dict[int, List[bool]] = {
            img_i: [False] * len(box_list)
            for img_i, box_list in gts_by_cls_img[cid].items()
        }
        tps = np.zeros(len(cls_preds), dtype=np.float64)
        fps = np.zeros(len(cls_preds), dtype=np.float64)

        for idx, (_, img_i, p_box) in enumerate(cls_preds):
            gt_list = gts_by_cls_img[cid].get(img_i, [])
            best_iou = 0.0
            best_gt_j = -1
            for gt_j, g_box in enumerate(gt_list):
                if matched_flags[img_i][gt_j]:
                    continue
                iou = _compute_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_j = gt_j
            if best_gt_j >= 0 and best_iou >= iou_threshold:
                matched_flags[img_i][best_gt_j] = True
                tps[idx] = 1.0
                matched_ious.append(best_iou)
            else:
                fps[idx] = 1.0

        tp_total += int(tps.sum())
        fp_total += int(fps.sum())

        if len(cls_preds) == 0:
            class_aps.append(0.0)
            continue

        cum_tp = np.cumsum(tps)
        cum_fp = np.cumsum(fps)
        recalls = cum_tp / float(n_gt)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

        # Continuous VOC/COCO-style precision envelope integration
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        ap = float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))
        class_aps.append(ap)

    map_50 = float(np.mean(class_aps)) if class_aps else 0.0
    precision = float(tp_total / (tp_total + fp_total)) if (tp_total + fp_total) > 0 else 0.0
    recall = float(tp_total / gt_total) if gt_total > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    return {
        "mAP_50": round(map_50, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "meanIoU": round(mean_iou, 4),
    }


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def train_yolo_detector(
    zip_bytes: bytes,
    epochs: int = 12,
    image_size: int = 64,
    lr: float = 0.004,
    batch_size: int = 8,
    test_size: float = 0.2,
    random_state: int = 42,
    grid_size: int = 4,
) -> Dict[str, Any]:
    """Train CompactYOLODetector on a YOLO-format bounding-box dataset."""
    torch.manual_seed(int(random_state))
    np.random.seed(int(random_state))

    items, class_names = _extract_yolo_dataset(zip_bytes)
    if len(items) < 4:
        raise ValueError("YOLO detection training requires at least 4 labeled images.")

    num_classes = max(1, len(class_names))
    tensors = []
    targets = []  # (S, S, 5 + C)
    gt_boxes_list = []

    for item in items:
        with Image.open(io.BytesIO(item["bytes"])) as im:
            tensors.append(_pil_to_normalized_tensor(im, image_size))

        t = torch.zeros((grid_size, grid_size, 5 + num_classes), dtype=torch.float32)
        for cid, cx, cy, w, h in item["boxes"]:
            if not (0 <= cid < num_classes):
                raise ValueError(f"YOLO box class_id {cid} out of valid range [0, {num_classes - 1}]")
            gx = min(grid_size - 1, max(0, int(cx * grid_size)))
            gy = min(grid_size - 1, max(0, int(cy * grid_size)))
            t[gy, gx, 0] = 1.0
            t[gy, gx, 1] = cx * grid_size - gx
            t[gy, gx, 2] = cy * grid_size - gy
            t[gy, gx, 3] = min(1.0, max(0.02, w))
            t[gy, gx, 4] = min(1.0, max(0.02, h))
            t[gy, gx, 5 + cid] = 1.0
        targets.append(t)
        gt_boxes_list.append(item["boxes"])

    indices = np.arange(len(tensors))
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=random_state)

    X_tr = torch.stack([tensors[i] for i in train_idx])
    Y_tr = torch.stack([targets[i] for i in train_idx])
    X_te = torch.stack([tensors[i] for i in test_idx])
    Y_te = torch.stack([targets[i] for i in test_idx])

    model = CompactYOLODetector(num_classes=num_classes, grid_size=grid_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    smooth_l1 = nn.SmoothL1Loss(reduction="none")

    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    n_epochs = max(3, min(int(epochs), 50))
    bs = max(2, min(int(batch_size), len(X_tr)))

    def _compute_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        obj_mask = target[..., 0] > 0.5
        obj_loss = bce(pred[..., 0], target[..., 0]).mean()
        if obj_mask.any():
            pred_box = torch.sigmoid(pred[..., 1:5])
            box_loss = smooth_l1(pred_box[obj_mask], target[..., 1:5][obj_mask]).mean() * 4.0
            cls_loss = bce(pred[..., 5:][obj_mask], target[..., 5:][obj_mask]).mean()
        else:
            box_loss = torch.tensor(0.0)
            cls_loss = torch.tensor(0.0)
        return obj_loss + box_loss + cls_loss

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr))
        total_loss = 0.0
        for start in range(0, len(X_tr), bs):
            idx_b = perm[start:start + bs]
            xb, yb = X_tr[idx_b], Y_tr[idx_b]
            optimizer.zero_grad()
            pred = model(xb)
            loss = _compute_loss(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_te)
            val_loss = float(_compute_loss(val_pred, Y_te).item())
            # Objectness + top-class accuracy proxy on positive cells
            pos_mask = Y_te[..., 0] > 0.5
            if pos_mask.any():
                pred_cls = val_pred[..., 5:][pos_mask].argmax(dim=-1)
                true_cls = Y_te[..., 5:][pos_mask].argmax(dim=-1)
                val_acc = float((pred_cls == true_cls).float().mean().item())
            else:
                val_acc = 0.0

        history.append({
            "epoch": epoch,
            "train_loss": round(total_loss / max(len(X_tr), 1), 5),
            "val_loss": round(val_loss, 5),
            "val_metric": round(val_acc, 4),
        })

    fit_time_ms = (time.perf_counter() - t0) * 1000
    model.eval()
    with torch.no_grad():
        val_out = model(X_te)
        pos_mask = Y_te[..., 0] > 0.5
        det_acc = (
            float((val_out[..., 5:][pos_mask].argmax(dim=-1) == Y_te[..., 5:][pos_mask].argmax(dim=-1)).float().mean().item())
            if pos_mask.any() else 0.0
        )
        tr_out = model(X_tr)
        tr_pos = Y_tr[..., 0] > 0.5
        tr_acc = (
            float((tr_out[..., 5:][tr_pos].argmax(dim=-1) == Y_tr[..., 5:][tr_pos].argmax(dim=-1)).float().mean().item())
            if tr_pos.any() else 0.0
        )

    val_gt_boxes = [gt_boxes_list[int(i)] for i in test_idx]
    det_eval = _compute_detection_map50(
        val_out,
        val_gt_boxes,
        num_classes=num_classes,
        grid_size=grid_size,
        iou_threshold=0.50,
    )
    metrics = {
        "mAP_50": det_eval["mAP_50"],
        "precision": det_eval["precision"],
        "recall": det_eval["recall"],
        "f1": det_eval["f1"],
        "meanIoU": det_eval["meanIoU"],
        "accuracy": round(det_acc, 4),
    }

    from services.artifact_security import sign_artifact_bytes

    clean_state = {k: v.detach().cpu() for k, v in model.cpu().state_dict().items()}
    ckpt_buf = io.BytesIO()
    torch.save({
        "state_dict": clean_state,
        "class_names": list(class_names),
        "image_size": int(image_size),
        "grid_size": int(grid_size),
        "architecture": "yolo_detector",
        "task_type": "object_detection",
    }, ckpt_buf)

    model_id = str(uuid.uuid4())
    return {
        "id": model_id,
        "name": f"YOLO Grid Detector ({n_epochs}ep)",
        "algorithm": "CompactYOLODetector",
        "framework": "pytorch",
        "problemType": "vision",
        "status": "trained",
        "metrics": metrics,
        "cvScore": round(det_acc, 4),
        "cvStd": 0.0,
        "trainScore": round(tr_acc, 4),
        "testScore": round(det_acc, 4),
        "fitTimeMs": round(fit_time_ms, 2),
        "isBest": True,
        "isOverfit": (tr_acc - det_acc) > 0.25,
        "isUnderfit": det_acc < 0.4 and tr_acc < 0.5,
        "trainingHistory": history,
        "targetClasses": class_names,
        "explainability": {"modelId": model_id, "featureImportance": [], "permutationImportance": [], "shapSummary": []},
        "checkpointBytes": sign_artifact_bytes(ckpt_buf.getvalue()),
    }


def load_vision_checkpoint(checkpoint_bytes: bytes) -> Dict[str, Any]:
    from services.artifact_security import verify_artifact_bytes

    verified_bytes = verify_artifact_bytes(checkpoint_bytes)
    ckpt = torch.load(io.BytesIO(verified_bytes), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("state_dict"), dict):
        raise ValueError("Invalid vision checkpoint structure")
    class_names = ckpt.get("class_names")
    if not isinstance(class_names, list) or not all(isinstance(c, str) for c in class_names):
        raise ValueError("Invalid vision checkpoint class_names")
    architecture = ckpt.get("architecture", "compact_cnn")
    task_type = ckpt.get("task_type", "object_detection" if architecture == "yolo_detector" else "classification")

    if task_type == "object_detection" or architecture == "yolo_detector":
        grid_size = int(ckpt.get("grid_size", 4))
        model = CompactYOLODetector(num_classes=len(class_names), grid_size=grid_size)
    else:
        arch_key = architecture if architecture in ("compact_cnn", "resnet18", "mobilenet_v3_small") else "compact_cnn"
        model, _, _ = _build_classification_backbone(arch_key, num_classes=len(class_names), pretrained=False)

    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return {
        "model": model,
        "class_names": class_names,
        "image_size": int(ckpt.get("image_size", 48)),
        "architecture": architecture,
        "task_type": task_type,
        "grid_size": int(ckpt.get("grid_size", 4)),
    }


def _decode_yolo_detections(
    out: torch.Tensor, orig_w: int, orig_h: int, class_names: List[str], grid_size: int
) -> Dict[str, Any]:
    boxes: List[Dict[str, Any]] = []
    for gy in range(grid_size):
        for gx in range(grid_size):
            cell = out[gy, gx]
            obj_conf = float(torch.sigmoid(cell[0]).item())
            cls_probs = torch.softmax(cell[5:], dim=-1)
            cls_idx = int(cls_probs.argmax().item())
            cls_conf = float(cls_probs[cls_idx].item())
            score = obj_conf * cls_conf
            cx = (gx + float(torch.sigmoid(cell[1]).item())) / grid_size
            cy = (gy + float(torch.sigmoid(cell[2]).item())) / grid_size
            w = max(0.05, min(0.95, float(torch.sigmoid(cell[3]).item())))
            h = max(0.05, min(0.95, float(torch.sigmoid(cell[4]).item())))
            x1 = max(0.0, cx - w / 2.0)
            y1 = max(0.0, cy - h / 2.0)
            x2 = min(1.0, cx + w / 2.0)
            y2 = min(1.0, cy + h / 2.0)
            boxes.append({
                "label": class_names[cls_idx] if cls_idx < len(class_names) else f"object_{cls_idx}",
                "confidence": round(score, 4),
                "bbox_norm": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
                "bbox": [round(x1 * orig_w, 1), round(y1 * orig_h, 1), round(x2 * orig_w, 1), round(y2 * orig_h, 1)],
            })

    boxes.sort(key=lambda b: b["confidence"], reverse=True)
    selected: List[Dict[str, Any]] = []
    for cand in boxes:
        if cand["confidence"] < 0.2 and len(selected) >= 1:
            continue
        if all(_compute_iou(cand["bbox_norm"], kept["bbox_norm"]) < 0.45 for kept in selected):
            selected.append(cand)
        if len(selected) >= 5:
            break
    if not selected and boxes:
        selected = [boxes[0]]

    top = selected[0]
    probs_map: Dict[str, float] = {c: 0.0 for c in class_names}
    for b in selected:
        probs_map[b["label"]] = max(probs_map.get(b["label"], 0.0), b["confidence"])

    return {
        "prediction": top["label"],
        "confidence": top["confidence"],
        "probabilities": probs_map,
        "boxes": selected,
        "image_size": [orig_w, orig_h],
    }


def predict_vision_batch(loaded: Dict[str, Any], image_bytes_list: List[bytes]) -> Dict[str, Any]:
    """Run a single vectorized PyTorch forward pass across N decoded image tensors (classification & YOLO)."""
    if not image_bytes_list:
        raise ValueError("At least one image is required for batch vision inference")

    t0 = time.perf_counter()
    image_size = loaded["image_size"]
    tensors: List[torch.Tensor] = []
    orig_sizes: List[Tuple[int, int]] = []
    for raw_bytes in image_bytes_list:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            orig_sizes.append(im.size)
            tensors.append(_pil_to_normalized_tensor(im, image_size))

    batch_tensor = torch.stack(tensors, dim=0)
    model = loaded["model"]
    class_names: List[str] = loaded["class_names"]
    task_type = loaded.get("task_type", "classification")

    items: List[Dict[str, Any]] = []
    if task_type == "object_detection":
        grid_size = int(loaded.get("grid_size", 4))
        with torch.no_grad():
            out_batch = model(batch_tensor)  # (B, S, S, 5+C)
        for out_tensor, (orig_w, orig_h) in zip(out_batch, orig_sizes):
            items.append(_decode_yolo_detections(out_tensor, orig_w, orig_h, class_names, grid_size))
    else:
        with torch.no_grad():
            logits = model(batch_tensor)
            probs_batch = torch.softmax(logits, dim=1).tolist()
        for probs in probs_batch:
            best_idx = int(np.argmax(probs))
            items.append(
                {
                    "prediction": class_names[best_idx],
                    "confidence": round(float(probs[best_idx]), 4),
                    "probabilities": {c: round(float(p), 4) for c, p in zip(class_names, probs)},
                }
            )

    batch_latency_ms = (time.perf_counter() - t0) * 1000
    return {
        "batch_latency_ms": round(batch_latency_ms, 2),
        "per_item_latency_ms": round(batch_latency_ms / len(items), 3),
        "items": items,
    }


def predict_vision_bytes(loaded: Dict[str, Any], image_bytes: bytes) -> Dict[str, Any]:
    batch_res = predict_vision_batch(loaded, [image_bytes])
    item = batch_res["items"][0]
    item["latency_ms"] = batch_res["batch_latency_ms"]
    return item
