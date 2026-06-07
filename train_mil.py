"""Train an attention-MIL whole-image model (the fix for the max-pool collapse).

Pipeline:
  1. For every mini-MIAS image, tile the breast region and cache the frozen-backbone
     features per tile (deterministic + a few augmented bags for regularization).
  2. Train a gated attention-MIL head on IMAGE-LEVEL labels (malignant if any M lesion).
  3. Patient-grouped Stratified 5-fold CV -> honest whole-image AUC + pooled OOF +
     threshold via Youden's J. Then train a final head on all images.
  4. Save artifacts/model_mil.pt (backbone + head, self-contained) and update
     artifacts/deployment.json with the whole-image deployment metric + threshold.

Run from repo root:  py train_mil.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from app import config as app_config            # noqa: E402
from app import inference as infer              # noqa: E402
sys.path.insert(0, str(ROOT / "training"))
import data as train_data                        # noqa: E402
import config as train_config                    # noqa: E402

DEVICE = "cpu"
N_AUG = 2            # augmented bags per image (regularization)
EPOCHS = 60
LR = 1e-3
WD = 1e-4
PATCH = 256


# --------------------------------------------------------------------------- #
def cache_features():
    """Return refs, y, groups, det_bags, aug_bags (tile features per image)."""
    extractor = infer.build_feature_extractor(DEVICE)
    det_tf = train_data.build_transforms(False)
    aug_tf = train_data.build_transforms(True)

    data_dir = train_data.ensure_dataset()
    pgms, info = train_data._scan(data_dir)
    labels = train_data.parse_labels(info)
    refs = sorted(labels)

    y = np.array([labels[r] for r in refs])
    groups = np.array([train_data._patient_group(r) for r in refs])
    det_bags, aug_bags = [], []

    print(f"Caching tile features for {len(refs)} images (det + {N_AUG} augmented)…", flush=True)
    for n, r in enumerate(refs, start=1):
        image = np.asarray(Image.open(pgms[r]).convert("L"), dtype=np.uint8)
        pos = infer.tile_boxes(image, app_config.FG_THRESHOLD, PATCH,
                               app_config.TILE_STRIDE, app_config.MAX_TILES,
                               app_config.TILE_MIN_FOREGROUND)
        with torch.no_grad():
            det_bags.append(extractor(infer.tiles_to_tensor(image, pos, PATCH, det_tf).to(DEVICE)).cpu())
            aug_bags.append([extractor(infer.tiles_to_tensor(image, pos, PATCH, aug_tf).to(DEVICE)).cpu()
                             for _ in range(N_AUG)])
        if n % 25 == 0 or n == len(refs):
            print(f"  cached {n}/{len(refs)} images", flush=True)
    return refs, y, groups, det_bags, aug_bags


def _class_weights(labels):
    counts = np.array([(labels == 0).sum(), (labels == 1).sum()], dtype=float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (2.0 * counts)
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def _probs(head, idx, det_bags):
    head.eval()
    out = []
    with torch.no_grad():
        for i in idx:
            logits, _ = head(det_bags[i].to(DEVICE))
            out.append(float(torch.softmax(logits, dim=1)[0, 1]))
    return np.array(out)


def train_head(train_idx, val_idx, y, det_bags, aug_bags, seed):
    head = infer.AttentionHead(train_config.DROPOUT).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=WD)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(y[train_idx]))

    bags = []
    for i in train_idx:
        bags.append((det_bags[i], int(y[i])))
        for b in aug_bags[i]:
            bags.append((b, int(y[i])))

    rng = np.random.default_rng(seed)
    best_auc, best_state = -1.0, None
    for _ in range(EPOCHS):
        head.train()
        for j in rng.permutation(len(bags)):
            h, lab = bags[j]
            opt.zero_grad()
            logits, _ = head(h.to(DEVICE))
            loss = criterion(logits, torch.tensor([lab], device=DEVICE))
            loss.backward()
            opt.step()
        vp = _probs(head, val_idx, det_bags)
        auc = roc_auc_score(y[val_idx], vp) if len(np.unique(y[val_idx])) > 1 else float("nan")
        if not np.isnan(auc) and auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    return head, best_auc


def _youden(y_true, scores):
    fpr, tpr, thr = roc_curve(y_true, scores)
    return float(min(max(thr[int(np.argmax(tpr - fpr))], 0.0), 1.0))


def _carve_val(subset_idx, y, groups, seed):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(subset_idx, y[subset_idx], groups[subset_idx]))
    return subset_idx[tr], subset_idx[va]


# --------------------------------------------------------------------------- #
def main():
    seed = train_config.SEED
    refs, y, groups, det_bags, aug_bags = cache_features()
    n_mal = int(y.sum())
    print(f"Images: {len(y)} | malignant={n_mal} | negative={len(y) - n_mal}")

    idx = np.arange(len(y))
    sgkf = StratifiedGroupKFold(n_splits=train_config.N_FOLDS, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    per_fold = []

    print(f"\n{train_config.N_FOLDS}-fold patient-grouped CV (attention-MIL):")
    for fi, (trainval, test) in enumerate(sgkf.split(idx, y, groups), start=1):
        tr, va = _carve_val(trainval, y, groups, seed)
        head, _ = train_head(tr, va, y, det_bags, aug_bags, seed)
        thr = _youden(y[va], _probs(head, va, det_bags))
        tp = _probs(head, test, det_bags)
        oof[test] = tp
        pred = (tp >= thr).astype(int)
        auc = roc_auc_score(y[test], tp) if len(np.unique(y[test])) > 1 else float("nan")
        sens = ((pred == 1) & (y[test] == 1)).sum() / max(1, (y[test] == 1).sum())
        spec = ((pred == 0) & (y[test] == 0)).sum() / max(1, (y[test] == 0).sum())
        per_fold.append({"fold": fi, "n_test": int(len(test)), "threshold": round(thr, 4),
                         "roc_auc": float(auc), "sensitivity_recall": float(sens),
                         "specificity": float(spec)})
        print(f"  fold {fi}: n_test={len(test):3d} thr={thr:.3f} AUC={auc:.3f} "
              f"sens={sens:.3f} spec={spec:.3f}")

    pooled_auc = float(roc_auc_score(y, oof))
    aucs = [f["roc_auc"] for f in per_fold if not np.isnan(f["roc_auc"])]
    print(f"\nCV ROC AUC: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}   |   pooled OOF AUC: {pooled_auc:.3f}")

    # --- final model on all images -----------------------------------------
    print("\nTraining final attention-MIL head on all images…")
    tr, va = _carve_val(idx, y, groups, seed)
    final_head, _ = train_head(tr, va, y, det_bags, aug_bags, seed)
    thr = _youden(y[va], _probs(final_head, va, det_bags))
    pred = (oof >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
    print(f"Operating threshold (Youden's J): {thr:.3f} | pooled sens={sens:.3f} spec={spec:.3f}")

    # --- assemble + save self-contained MIL model --------------------------
    mil = infer.MILModel(dropout=train_config.DROPOUT, pretrained=True)
    mil.head.load_state_dict(final_head.state_dict())
    mil.eval()
    cv_mean = {"roc_auc": float(np.mean(aucs)),
               "sensitivity_recall": float(np.mean([f["sensitivity_recall"] for f in per_fold])),
               "specificity": float(np.mean([f["specificity"] for f in per_fold]))}
    torch.save({
        "state_dict": mil.state_dict(), "arch": "mil_resnet18", "num_classes": 2,
        "dropout": train_config.DROPOUT, "img_size": train_config.IMG_SIZE,
        "imagenet_mean": train_config.IMAGENET_MEAN, "imagenet_std": train_config.IMAGENET_STD,
        "class_names": train_config.CLASS_NAMES, "operating_threshold": thr,
        "meta": {"patch_size_px": PATCH, "cv_mean": cv_mean, "pooled_oof_auc": pooled_auc,
                 "method": "attention-MIL over tile features"},
    }, app_config.MIL_MODEL_PATH)
    print(f"Saved {app_config.MIL_MODEL_PATH}")

    deployment = {
        "model": "model_mil.pt",
        "method": "attention-MIL (gated) over frozen ResNet18 tile features",
        "whole_image_threshold": thr,
        "calibrated_on": f"{len(y)} whole mini-MIAS images, patient-grouped {train_config.N_FOLDS}-fold CV",
        "whole_image_metrics": {
            "roc_auc_cv_mean": cv_mean["roc_auc"], "roc_auc_pooled_oof": pooled_auc,
            "sensitivity_recall": sens, "specificity": spec,
            "accuracy": (tp + tn) / len(y),
            "confusion_matrix": {"true_negative": tn, "false_positive": fp,
                                 "false_negative": fn, "true_positive": tp},
            "n_images": int(len(y)), "n_malignant": n_mal,
        },
        "per_fold": per_fold,
        "note": "Whole-image deployment metric via attention-MIL — replaces the earlier "
                "max-pool approach (which was ~chance because the max saturates on every breast).",
    }
    app_config.DEPLOYMENT_PATH.write_text(json.dumps(deployment, indent=2))
    print(f"Updated {app_config.DEPLOYMENT_PATH}")


if __name__ == "__main__":
    main()
