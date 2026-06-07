"""Model loading + whole-image inference.

Two model types are supported (auto-detected from the checkpoint):
  * patch / max-pool (legacy): a ResNet18+linear patch classifier; whole-image score
    = max malignant prob over tiles. (Near-chance: max saturates on every breast.)
  * attention-MIL (deployed): a frozen ResNet18 backbone + attention head that weighs
    ALL tiles of an image together and predicts the whole-image label directly. The
    attention weights also give a principled "most suspicious region" for the overlay.

The model file is self-describing, so nothing from the training package is imported.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision import models, transforms


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
def _patch_model(dropout: float, num_classes: int = 2) -> nn.Module:
    net = models.resnet18(weights=None)
    net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.fc.in_features, num_classes))
    return net


class AttentionHead(nn.Module):
    """Gated attention-MIL pooling (Ilse et al. 2018) over one image's tile features."""

    def __init__(self, dropout: float = 0.5, feat: int = 512, att_dim: int = 128,
                 num_classes: int = 2):
        super().__init__()
        self.att_V = nn.Linear(feat, att_dim)
        self.att_U = nn.Linear(feat, att_dim)
        self.att_w = nn.Linear(att_dim, 1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, num_classes))

    def forward(self, h: torch.Tensor):
        # h: [N_tiles, feat]
        a = self.att_w(torch.tanh(self.att_V(h)) * torch.sigmoid(self.att_U(h)))  # [N,1]
        A = torch.softmax(a, dim=0)
        z = (A * h).sum(dim=0, keepdim=True)            # attention-weighted bag vector [1,feat]
        return self.classifier(z), A                     # (logits[1,C], attention[N,1])


class MILModel(nn.Module):
    """Frozen ImageNet ResNet18 backbone + attention-MIL head."""

    def __init__(self, dropout: float = 0.5, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = AttentionHead(dropout)

    def forward(self, tiles: torch.Tensor):
        # tiles: [N_tiles, 3, H, W] for ONE image
        return self.head(self.backbone(tiles))


def build_feature_extractor(device: str = "cpu") -> nn.Module:
    """Frozen ImageNet ResNet18 (fc removed) -> 512-d features (training-time use)."""
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval().to(device)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_model(path: Path, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("arch") == "mil_resnet18":
        net = MILModel(dropout=ckpt.get("dropout", 0.5), pretrained=False)
    else:
        net = _patch_model(ckpt.get("dropout", 0.5), ckpt.get("num_classes", 2))
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    return net, ckpt


def build_transform(ckpt) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["imagenet_mean"], ckpt["imagenet_std"]),
    ])


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #
def _foreground_bbox(image: np.ndarray, fg_threshold: int):
    mask = image > fg_threshold
    if not mask.any():
        h, w = image.shape
        return 0, 0, h, w
    rows, cols = np.nonzero(mask)
    return int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1


def _axis_positions(start: int, end: int, size: int, stride: int):
    last = max(start, end - size)
    if last <= start:
        return [start]
    pos = list(range(start, last + 1, stride))
    if pos[-1] != last:
        pos.append(last)
    return pos


def _tile_positions(bbox, patch: int, stride: int, max_tiles: int):
    r0, c0, r1, c1 = bbox
    while True:
        ys = _axis_positions(r0, r1, patch, stride)
        xs = _axis_positions(c0, c1, patch, stride)
        if len(ys) * len(xs) <= max_tiles:
            return [(y, x) for y in ys for x in xs]
        stride = int(stride * 1.5) + 1


def tile_boxes(image, fg_threshold, patch, stride, max_tiles, min_fg):
    """Return a list of (y, x) tile top-left positions over the breast region."""
    bbox = _foreground_bbox(image, fg_threshold)
    kept = []
    for y, x in _tile_positions(bbox, patch, stride, max_tiles):
        tile = image[y:y + patch, x:x + patch]
        if tile.size == 0 or (tile > fg_threshold).mean() < min_fg:
            continue
        kept.append((y, x))
    if not kept:                                          # fallback: breast-region corner
        kept = [(bbox[0], bbox[1])]
    return kept


def tiles_to_tensor(image, positions, patch, transform) -> torch.Tensor:
    return torch.stack([
        transform(Image.fromarray(image[y:y + patch, x:x + patch]).convert("RGB"))
        for y, x in positions
    ])


def _region(positions, idx, patch, w, h) -> dict:
    ry, rx = positions[idx]
    return {"x": int(rx), "y": int(ry), "size": int(min(patch, w - rx, h - ry))}


def _patch_size(ckpt, override):
    return override or int(ckpt.get("meta", {}).get("patch_size_px", 256))


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def predict_image(image, model, transform, ckpt, threshold, device="cpu", *,
                  fg_threshold=25, patch_size=None, stride=128, max_tiles=120, min_fg=0.30):
    """Patch classifier + max-pool over tiles (legacy path)."""
    h, w = image.shape
    patch = _patch_size(ckpt, patch_size)
    pos = tile_boxes(image, fg_threshold, patch, stride, max_tiles, min_fg)
    tensors = tiles_to_tensor(image, pos, patch, transform).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensors), dim=1)[:, 1].cpu().numpy()
    i = int(probs.argmax())
    return _payload(float(probs[i]), threshold, pos, i, patch, w, h, len(pos), ckpt)


def predict_image_mil(image, model, transform, ckpt, threshold, device="cpu", *,
                      fg_threshold=25, patch_size=None, stride=128, max_tiles=120, min_fg=0.30):
    """Attention-MIL: weigh all tiles together; region = most-attended tile."""
    h, w = image.shape
    patch = _patch_size(ckpt, patch_size)
    pos = tile_boxes(image, fg_threshold, patch, stride, max_tiles, min_fg)
    tensors = tiles_to_tensor(image, pos, patch, transform).to(device)
    with torch.no_grad():
        logits, A = model(tensors)
        prob = float(torch.softmax(logits, dim=1)[0, 1])
        attn = A.squeeze(1).cpu().numpy()
    i = int(attn.argmax())
    return _payload(prob, threshold, pos, i, patch, w, h, len(pos), ckpt)


def _payload(prob, threshold, pos, i, patch, w, h, n_tiles, ckpt) -> dict:
    label = int(prob >= threshold)
    classes = ckpt.get("class_names", ["Benign/Normal", "Malignant"])
    return {
        "prediction": classes[label],
        "label": label,
        "confidence": prob if label == 1 else 1.0 - prob,
        "malignant_probability": prob,
        "threshold": float(threshold),
        "most_suspicious_region": _region(pos, i, patch, w, h),
        "image_width": int(w),
        "image_height": int(h),
        "n_tiles_scanned": int(n_tiles),
    }
