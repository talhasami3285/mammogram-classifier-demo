"""Calibrate the WHOLE-IMAGE decision threshold for the deployment API.

The Phase-1 threshold was tuned on single patches, but /predict reports the MAX
malignant probability across many tiles — which runs systematically higher. Reusing
the patch threshold would make the API call almost everything malignant.

This script runs the real tile-scan pipeline over every labelled mini-MIAS image,
collects the per-image max malignant probability, picks the operating threshold via
Youden's J on those whole-image scores, and writes artifacts/deployment.json. The
resulting whole-image sensitivity/specificity/AUC is the realistic DEPLOYMENT metric
(kept separate from the patch-level metric in metrics.json).

Run from repo root:  py calibrate.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
# Import app modules via their package (app.config / app.inference) so the name
# 'config' does not clash with training's bare 'import config'.
sys.path.insert(0, str(ROOT))
from app import config as app_config           # noqa: E402
from app import inference as infer             # noqa: E402
# training/ is a flat set of scripts; add it so 'import data' (-> bare 'import config'
# -> training/config) resolves correctly for dataset access.
sys.path.insert(0, str(ROOT / "training"))
import data as train_data                       # noqa: E402


def _youden_threshold(y_true, scores) -> float:
    fpr, tpr, thr = roc_curve(y_true, scores)
    best = thr[int(np.argmax(tpr - fpr))]
    return float(min(max(best, 0.0), 1.0))


def main() -> None:
    device = "cpu"
    model, ckpt = infer.load_model(app_config.MODEL_PATH, device)
    transform = infer.build_transform(ckpt)

    data_dir = train_data.ensure_dataset()
    pgms, info = train_data._scan(data_dir)
    labels = train_data.parse_labels(info)     # image-level: ref -> is_malignant

    print(f"Tile-scanning {len(labels)} whole images for calibration…")
    scores, y = [], []
    for ref, is_mal in labels.items():
        path = pgms.get(ref)
        if path is None:
            continue
        image = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
        r = infer.predict_image(
            image, model, transform, ckpt, threshold=0.5, device=device,
            fg_threshold=app_config.FG_THRESHOLD, stride=app_config.TILE_STRIDE,
            max_tiles=app_config.MAX_TILES, min_fg=app_config.TILE_MIN_FOREGROUND,
        )
        scores.append(r["malignant_probability"])
        y.append(int(is_mal))

    scores, y = np.array(scores), np.array(y)
    thr = _youden_threshold(y, scores)
    pred = (scores >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    auc = float(roc_auc_score(y, scores))
    mean_mal, mean_neg = float(scores[y == 1].mean()), float(scores[y == 0].mean())

    print(f"\nWhole-image scores: malignant mean={mean_mal:.3f} vs negative mean={mean_neg:.3f}")
    if mean_mal <= mean_neg:
        print("  WARNING: malignant images do not score higher — investigate before trusting.")
    print(f"Chosen whole-image threshold (Youden's J): {thr:.3f}")
    print(f"Deployment metrics  AUC={auc:.3f}  sensitivity={sens:.3f}  specificity={spec:.3f}")

    deployment = {
        "whole_image_threshold": thr,
        "calibrated_on": f"{len(y)} whole mini-MIAS images via tile-scan (max malignant prob)",
        "patch_threshold_for_reference": float(ckpt.get("operating_threshold", 0.5)),
        "mean_score_malignant": mean_mal,
        "mean_score_negative": mean_neg,
        "whole_image_metrics": {
            "roc_auc": auc, "sensitivity_recall": sens, "specificity": spec,
            "accuracy": (tp + tn) / len(y),
            "confusion_matrix": {"true_negative": tn, "false_positive": fp,
                                 "false_negative": fn, "true_positive": tp},
            "n_images": int(len(y)), "n_malignant": int(y.sum()),
        },
        "note": "Deployment (whole-image) metric — distinct from the patch-level "
                "metric in metrics.json. Tile-scan max-pooling biases scores upward, "
                "so this threshold is higher than the patch threshold.",
    }
    app_config.DEPLOYMENT_PATH.write_text(json.dumps(deployment, indent=2))
    print(f"\nWrote {app_config.DEPLOYMENT_PATH}")


if __name__ == "__main__":
    main()
