"""ResNet18 model definition + checkpoint helpers.

Kept separate so the Phase 2 FastAPI backend can import the exact same
build/load logic instead of duplicating it.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models

import config


def build_head(dropout: float, in_features: int = 512, num_classes: int = 2) -> nn.Module:
    """The trainable classifier head: dropout + a single linear layer."""
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))


def build_model(num_classes: int = 2, pretrained: bool = True,
                dropout: float = config.DROPOUT) -> nn.Module:
    """Full ResNet18 with a dropout+linear head (matches the deployed model)."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = build_head(dropout, net.fc.in_features, num_classes)
    return net


def build_feature_extractor(pretrained: bool = True) -> nn.Module:
    """Frozen ResNet18 backbone (fc removed) that outputs 512-d features.

    Uses the same deterministic ImageNet weights as build_model(), so a head
    trained on these features works when attached to the full model's backbone.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Identity()
    for p in net.parameters():
        p.requires_grad_(False)
    net.eval()
    return net


def save_checkpoint(model: nn.Module, path: Path, meta: dict,
                    operating_threshold: float = 0.5) -> None:
    """Persist weights + everything Phase 2 needs to rebuild and use the model.

    operating_threshold is the malignant-probability cutoff chosen on validation
    (for screening we favour sensitivity); the backend should use it, not 0.5.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": "resnet18",
            "num_classes": 2,
            "dropout": config.DROPOUT,
            "img_size": config.IMG_SIZE,
            "imagenet_mean": config.IMAGENET_MEAN,
            "imagenet_std": config.IMAGENET_STD,
            "class_names": config.CLASS_NAMES,
            "operating_threshold": operating_threshold,
            "meta": meta,
        },
        path,
    )


def load_checkpoint(path: Path, device: str = "cpu"):
    """Rebuild the architecture and load trained weights. Returns (model, ckpt)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = build_model(num_classes=ckpt.get("num_classes", 2), pretrained=False,
                      dropout=ckpt.get("dropout", config.DROPOUT))
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    return net, ckpt
