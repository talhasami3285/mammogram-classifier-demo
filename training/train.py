"""Phase 1 entry point: transfer-learning pipeline with honest cross-validation.

Strategy (chosen after a naive full fine-tune overfit to 0 sensitivity):
  1. Freeze the ImageNet ResNet18 backbone; train only a dropout+linear head.
  2. Cache backbone features once (deterministic + N_AUG augmented copies) so
     5-fold cross-validation is cheap.
  3. Patient-grouped Stratified 5-fold CV -> honest mean±std + pooled out-of-fold
     ROC/confusion matrix (every image is tested exactly once, never leaked).
  4. Decision threshold chosen on validation via Youden's J (screening-oriented).
  5. Train a FINAL model on all data for deployment; CV is its honest estimate.

Run from the repo root:
    py training/train.py            # or: python training/train.py

Produces in artifacts/: model.pt, metrics.json, roc_curve.png, confusion_matrix.png
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import config
import data as data_mod
import evaluate as ev
from model import build_feature_extractor, build_head, build_model, save_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Feature extraction (one-off, with the frozen backbone)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _backbone_pass(extractor, records, transform, device) -> np.ndarray:
    loader = DataLoader(
        data_mod.PatchDataset(records, transform),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )
    feats = [extractor(x.to(device)).cpu().numpy() for x, _ in loader]
    return np.concatenate(feats, axis=0)


def extract_features(extractor, records, device):
    """Return (det[N,512], aug[N,N_AUG,512], labels[N])."""
    det = _backbone_pass(extractor, records, data_mod.build_transforms(False), device)
    augs = [
        _backbone_pass(extractor, records, data_mod.build_transforms(True), device)
        for _ in range(config.N_AUG)
    ]
    aug = np.stack(augs, axis=1)
    labels = np.array([r.label for r in records])
    return det, aug, labels


# --------------------------------------------------------------------------- #
# Head training on cached features
# --------------------------------------------------------------------------- #
def _class_weights(labels, device) -> torch.Tensor:
    counts = np.array([(labels == 0).sum(), (labels == 1).sum()], dtype=float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (2.0 * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


def _flatten_aug(aug, idx, labels):
    """aug[idx] : [n, N_AUG, 512] -> [n*N_AUG, 512]; labels repeated per copy."""
    sub = aug[idx]
    n, a, d = sub.shape
    return sub.reshape(n * a, d), np.repeat(labels[idx], a)


def _head_probs(head, X, device) -> np.ndarray:
    head.eval()
    with torch.no_grad():
        logits = head(torch.tensor(X, dtype=torch.float32, device=device))
        return torch.softmax(logits, dim=1)[:, 1].cpu().numpy()


def train_head(train_X, train_y, val_X, val_y, device):
    """Train the dropout+linear head; keep the epoch with best validation AUC."""
    head = build_head(config.DROPOUT, config.FEATURE_DIM).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_y, device))

    Xtr = torch.tensor(train_X, dtype=torch.float32, device=device)
    ytr = torch.tensor(train_y, dtype=torch.long, device=device)

    best_auc, best_state = -1.0, None
    for _ in range(config.EPOCHS):
        head.train()
        opt.zero_grad()
        loss = criterion(head(Xtr), ytr)
        loss.backward()
        opt.step()

        val_prob = _head_probs(head, val_X, device)
        auc = ev.compute_metrics(val_y, val_prob)["roc_auc"]
        if not np.isnan(auc) and auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict(best_state)
    return head, best_auc


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
def cross_validate(records, det, aug, labels, device):
    folds = data_mod.grouped_stratified_folds(records, config.N_FOLDS, config.SEED)
    oof_prob = np.full(len(records), np.nan)
    oof_pred = np.full(len(records), -1, dtype=int)
    per_fold = []

    print(f"\n{config.N_FOLDS}-fold patient-grouped cross-validation:")
    for fi, (trainval_idx, test_idx) in enumerate(folds, start=1):
        tr_idx, val_idx = data_mod.carve_val(records, trainval_idx, config.SEED, 0.2)
        Xtr, ytr = _flatten_aug(aug, tr_idx, labels)
        head, _ = train_head(Xtr, ytr, det[val_idx], labels[val_idx], device)

        thr = ev.select_threshold_youden(labels[val_idx], _head_probs(head, det[val_idx], device))
        test_prob = _head_probs(head, det[test_idx], device)
        m = ev.compute_metrics(labels[test_idx], test_prob, threshold=thr)

        oof_prob[test_idx] = test_prob
        oof_pred[test_idx] = (test_prob >= thr).astype(int)
        per_fold.append({
            "fold": fi, "n_test": int(len(test_idx)), "threshold": round(thr, 4),
            "accuracy": m["accuracy"], "sensitivity_recall": m["sensitivity_recall"],
            "specificity": m["specificity"], "roc_auc": m["roc_auc"],
        })
        print(f"  fold {fi}: n_test={len(test_idx):2d} thr={thr:.3f} "
              f"AUC={m['roc_auc']:.3f} sens={m['sensitivity_recall']:.3f} "
              f"spec={m['specificity']:.3f} acc={m['accuracy']:.3f}")

    return per_fold, oof_prob, oof_pred


def _mean_std(per_fold, key):
    vals = [f[key] for f in per_fold if not np.isnan(f[key])]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), float("nan"))


# --------------------------------------------------------------------------- #
# Final model (trained on ALL data for deployment)
# --------------------------------------------------------------------------- #
def train_final(records, det, aug, labels, device):
    all_idx = np.arange(len(records))
    tr_idx, val_idx = data_mod.carve_val(records, all_idx, config.SEED, config.VAL_FRACTION)
    Xtr, ytr = _flatten_aug(aug, tr_idx, labels)
    head, val_auc = train_head(Xtr, ytr, det[val_idx], labels[val_idx], device)
    thr = ev.select_threshold_youden(labels[val_idx], _head_probs(head, det[val_idx], device))

    full = build_model(num_classes=2, pretrained=True, dropout=config.DROPOUT)
    full.fc = head.to("cpu")     # backbone weights identical to the feature extractor
    full.eval()
    return full, float(thr), float(val_auc), int(len(tr_idx)), int(len(val_idx))


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Train mini-MIAS binary classifier")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights")
    args = p.parse_args()
    config.EPOCHS = args.epochs

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    records = data_mod.build_patch_records()
    n_mal = sum(r.label for r in records)

    extractor = build_feature_extractor(pretrained=not args.no_pretrained).to(device)
    print("Extracting backbone features (one-off; deterministic + augmented copies)…")
    det, aug, labels = extract_features(extractor, records, device)

    # 1) honest evaluation via cross-validation
    per_fold, oof_prob, oof_pred = cross_validate(records, det, aug, labels, device)

    pooled = ev.compute_metrics(labels, oof_prob, threshold=0.5)  # AUC is threshold-free
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(labels, oof_pred, labels=[0, 1]).ravel()
    pooled_acc = (tp + tn) / len(labels)
    pooled_sens = tp / (tp + fn) if (tp + fn) else float("nan")
    pooled_spec = tn / (tn + fp) if (tn + fp) else float("nan")

    print("\nCross-validated performance (mean ± std across folds):")
    for key, lbl in (("roc_auc", "ROC AUC"), ("sensitivity_recall", "Sensitivity"),
                     ("specificity", "Specificity"), ("accuracy", "Accuracy")):
        mu, sd = _mean_std(per_fold, key)
        print(f"  {lbl:12s}: {mu:.3f} ± {sd:.3f}")
    print(f"\nPooled out-of-fold (all {len(labels)} images tested once):")
    print(f"  ROC AUC     : {pooled['roc_auc']:.3f}")
    print(f"  Sensitivity : {pooled_sens:.3f}  (caught {tp}/{tp+fn} malignant)")
    print(f"  Specificity : {pooled_spec:.3f}")
    print(f"  Accuracy    : {pooled_acc:.3f}")

    # 2) final deployment model on all data
    print("\nTraining final model on all data (for deployment)…")
    full, threshold, val_auc, n_tr, n_val = train_final(records, det, aug, labels, device)
    print(f"  final operating threshold (Youden's J on val): {threshold:.3f}")

    # 3) artifacts
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_mean = {k: _mean_std(per_fold, k)[0] for k in
               ("accuracy", "sensitivity_recall", "specificity", "roc_auc")}
    cv_std = {k: _mean_std(per_fold, k)[1] for k in
              ("accuracy", "sensitivity_recall", "specificity", "roc_auc")}

    report = {
        "dataset": "mini-MIAS",
        "task": "Malignant (positive) vs Benign/Normal (negative)",
        "seed": args.seed,
        "approach": (
            f"ROI patch-based ({config.PATCH_SIZE}px lesion-centered crops, one fixed "
            "size across classes to avoid scale leakage). Transfer learning: frozen "
            f"ImageNet ResNet18 backbone + dropout({config.DROPOUT})+linear head trained "
            f"on cached features with {config.N_AUG} augmented copies per patch. Honest "
            f"metrics from patient-grouped Stratified {config.N_FOLDS}-fold CV; decision "
            "threshold from Youden's J on validation. Final model trained on all patches. "
            "Deployment: the backend tile-scans an uploaded whole mammogram and reports "
            "the most suspicious region."
        ),
        "level": "patch",
        "patch_size_px": config.PATCH_SIZE,
        "totals": {"patches": len(records), "malignant": n_mal, "negative": len(records) - n_mal},
        "cross_validation": {
            "n_folds": config.N_FOLDS,
            "per_fold": per_fold,
            "mean": cv_mean,
            "std": cv_std,
            "pooled_out_of_fold": {
                "roc_auc": pooled["roc_auc"],
                "accuracy": pooled_acc,
                "sensitivity_recall": pooled_sens,
                "specificity": pooled_spec,
                "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                                     "false_negative": int(fn), "true_positive": int(tp)},
                "note": "Each image classified at its own fold's validation threshold.",
            },
        },
        "final_model": {
            "operating_threshold": threshold,
            "trained_on": f"all {len(records)} images ({n_tr} train / {n_val} val for selection)",
            "val_auc": val_auc,
        },
    }
    with open(config.ARTIFACTS_DIR / "metrics.json", "w") as fh:
        json.dump(report, fh, indent=2)

    save_checkpoint(full, config.ARTIFACTS_DIR / "model.pt",
                    meta={"cv_mean": cv_mean, "cv_std": cv_std, "val_auc": val_auc,
                          "seed": args.seed, "level": "patch", "patch_size_px": config.PATCH_SIZE,
                          "inference": "tile-scan whole mammogram; report max malignant prob"},
                    operating_threshold=threshold)

    ev.plot_roc(labels, oof_prob, config.ARTIFACTS_DIR / "roc_curve.png")
    ev.plot_confusion(labels, None, config.ARTIFACTS_DIR / "confusion_matrix.png",
                      y_pred=oof_pred,
                      title=f"Confusion Matrix (pooled out-of-fold, n={len(labels)})")

    print(f"\nArtifacts written to {config.ARTIFACTS_DIR}:")
    print("  model.pt, metrics.json, roc_curve.png, confusion_matrix.png")


if __name__ == "__main__":
    main()
