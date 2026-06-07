"""Backend configuration. The model file is self-describing (it stores image size,
normalization, class names, threshold and patch size), so the API does not need to
import any training code — keeping the deployment image lean and decoupled."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pt"               # patch classifier (legacy)
MIL_MODEL_PATH = ARTIFACTS_DIR / "model_mil.pt"       # attention-MIL (preferred)
DEPLOYMENT_PATH = ARTIFACTS_DIR / "deployment.json"   # whole-image calibration

# Phase 3 React build output; mounted at "/" when present (stub for now).
STATIC_DIR = ROOT / "frontend" / "dist"

VERSION = "0.1.0"

# --- Security / resource limits ---------------------------------------------
MAX_UPLOAD_MB = 25                 # reject larger uploads (protects free-tier memory)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# --- Tile-scan inference (whole mammogram -> patches) ------------------------
FG_THRESHOLD = 25                  # pixel intensity above this = breast tissue
TILE_STRIDE = 128                  # step between tiles (patch size is 256)
TILE_MIN_FOREGROUND = 0.30        # skip tiles that are mostly black background
MAX_TILES = 120                    # cap tiles/image (bounds latency + memory)
