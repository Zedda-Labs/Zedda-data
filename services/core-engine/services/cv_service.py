"""
AutoSage Core Engine — Computer Vision (PyTorch CNN) Service
Handles labeled image ZIP parsing, inspection galleries, real CNN training, and image inference.
"""

import base64
import io
import random
import time
import uuid
import zipfile
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset, DataLoader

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


def _extract_class_and_bytes(zip_bytes: bytes) -> List[Tuple[str, str, bytes, Tuple[int, int]]]:
    entries: List[Tuple[str, str, bytes, Tuple[int, int]]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
            if not parts or any(p.startswith("__MACOSX") or p.startswith(".") for p in parts):
                continue
            fname = parts[-1]
            ext = "." + fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
            if ext not in IMAGE_EXTENSIONS:
                continue
            if len(parts) < 2:
                continue
            # Use immediate parent directory as class label (handles root/class/img.png or class/img.png)
            class_name = parts[-2].strip()
            raw = zf.read(info)
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = im.convert("RGB")
                    size = rgb.size
            except Exception:
                continue
            entries.append((class_name, fname, raw, size))
    return entries


def _encode_thumbnail_data_url(raw_bytes: bytes, thumb_size: int = 72) -> str:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((thumb_size, thumb_size))
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def profile_vision_zip(zip_bytes: bytes) -> Dict[str, Any]:
    """Validate and profile a labeled image ZIP archive, returning metadata and thumbnails."""
    entries = _extract_class_and_bytes(zip_bytes)
    if len(entries) < 6:
        raise ValueError(
            "Image ZIP must contain at least 6 valid images organized in labeled subfolders (e.g. class_a/img1.png)."
        )

    counts = Counter(c for c, _, _, _ in entries)
    if len(counts) < 2:
        raise ValueError("Image dataset must contain at least 2 distinct class folders.")

    widths = [sz[0] for _, _, _, sz in entries]
    heights = [sz[1] for _, _, _, sz in entries]

    # Pick balanced sample thumbnails across classes (up to 12 total)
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
                    # Subtle clean wafer alignment grid
                    draw.rectangle([(4, 4), (image_size - 5, image_size - 5)], outline=(170, 210, 180), width=1)

                out = io.BytesIO()
                img.save(out, format="PNG")
                zf.writestr(f"{cname}/sample_{i:03d}.png", out.getvalue())

    return buf.getvalue()


def _pil_to_normalized_tensor(im: Image.Image, image_size: int) -> torch.Tensor:
    rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # H x W x 3
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr.transpose(2, 0, 1))  # 3 x H x W
    return tensor


def train_vision_cnn(
    zip_bytes: bytes,
    epochs: int = 12,
    image_size: int = 48,
    lr: float = 0.003,
    batch_size: int = 16,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train a real PyTorch CompactVisionCNN on an uploaded image ZIP dataset."""
    torch.manual_seed(int(random_state))
    np.random.seed(int(random_state))

    entries = _extract_class_and_bytes(zip_bytes)
    if len(entries) < 6:
        raise ValueError("Not enough valid images to train a Computer Vision classifier.")

    class_names = sorted(list({c for c, _, _, _ in entries}))
    if len(class_names) < 2:
        raise ValueError("Need at least 2 distinct image classes.")
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    tensors: List[torch.Tensor] = []
    labels: List[int] = []
    raw_items: List[bytes] = []
    for cname, _, raw, _ in entries:
        with Image.open(io.BytesIO(raw)) as im:
            tensors.append(_pil_to_normalized_tensor(im, image_size))
        labels.append(class_to_idx[cname])
        raw_items.append(raw)

    indices = np.arange(len(tensors))
    min_cnt = min(Counter(labels).values())
    strat = labels if min_cnt >= 2 and int(round(len(labels) * test_size)) >= len(class_names) else None
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=random_state, stratify=strat)

    train_ds = _InMemoryImageDataset([tensors[i] for i in train_idx], [labels[i] for i in train_idx], augment=True)
    test_ds = _InMemoryImageDataset([tensors[i] for i in test_idx], [labels[i] for i in test_idx], augment=False)

    bs = max(2, min(int(batch_size), len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=max(2, len(test_ds)), shuffle=False)

    model = CompactVisionCNN(num_classes=len(class_names))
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

    # Final evaluation on train and test splits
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
            }
            for i in range(min(8, len(test_preds)))
        ],
    }

    ckpt_buf = io.BytesIO()
    torch.save({
        "state_dict": model.cpu().state_dict(),
        "class_names": class_names,
        "image_size": image_size,
        "architecture": "CompactVisionCNN",
    }, ckpt_buf)

    model_id = str(uuid.uuid4())
    explainability["modelId"] = model_id

    return {
        "id": model_id,
        "name": f"CompactVisionCNN ({n_epochs}ep)",
        "algorithm": "CompactVisionCNN",
        "framework": "pytorch",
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
        "checkpointBytes": ckpt_buf.getvalue(),
    }


def load_vision_checkpoint(checkpoint_bytes: bytes) -> Dict[str, Any]:
    ckpt = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    model = CompactVisionCNN(num_classes=len(class_names))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return {
        "model": model,
        "class_names": class_names,
        "image_size": int(ckpt.get("image_size", 48)),
    }


def predict_vision_batch(loaded: Dict[str, Any], image_bytes_list: List[bytes]) -> Dict[str, Any]:
    """Run a single vectorized PyTorch CNN forward pass across N decoded image tensors."""
    if not image_bytes_list:
        raise ValueError("At least one image is required for batch vision inference")

    t0 = time.perf_counter()
    image_size = loaded["image_size"]
    tensors: List[torch.Tensor] = []
    for raw_bytes in image_bytes_list:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            tensors.append(_pil_to_normalized_tensor(im, image_size))

    batch_tensor = torch.stack(tensors, dim=0)
    model: CompactVisionCNN = loaded["model"]
    class_names: List[str] = loaded["class_names"]

    with torch.no_grad():
        logits = model(batch_tensor)
        probs_batch = torch.softmax(logits, dim=1).tolist()

    items: List[Dict[str, Any]] = []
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
