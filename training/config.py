"""Central configuration for the Phase 1 training pipeline.

Every tunable knob lives here so the pipeline is reproducible and easy to audit.
Paths are derived from this file's location, so the scripts work regardless of the
directory you launch them from.
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "mias"          # raw .pgm images + Info.txt land here
ARTIFACTS_DIR = ROOT / "artifacts"          # model + metrics + charts saved here

# --- Reproducibility ---------------------------------------------------------
SEED = 42

# --- Dataset facts (used for sanity checks) ----------------------------------
EXPECTED_TOTAL_IMAGES = 322   # mini-MIAS ships exactly 322 images
EXPECTED_MALIGNANT = 51       # ~51 malignant; we warn if the parsed count drifts far

# --- Split strategy ----------------------------------------------------------
# Target proportions of the FULL dataset.
TEST_FRACTION = 0.15
VAL_FRACTION = 0.15
# If the patient-grouped split leaves fewer malignant cases than this in the test
# set, we fall back to a label-stratified split (documented for the report).
MIN_MALIGNANT_TEST = 5

# --- ROI patch extraction ----------------------------------------------------
# Whole-image classification was near-chance (lesions vanish when a 1024px image
# is shrunk to 224). We instead classify lesion-centered PATCHES. A single fixed
# crop size for every class (malignant/benign/normal) prevents the model cheating
# on patch scale. mini-MIAS gives lesion (x, y, radius); y is measured from the
# image BOTTOM, so we convert row = height - y.
PATCH_SIZE = 256              # crop window in original pixels (then resized to IMG_SIZE)
NORMAL_FG_THRESHOLD = 25     # pixel intensity above this = breast tissue (not background)

# --- Image preprocessing -----------------------------------------------------
IMG_SIZE = 224                # ResNet18 input size
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
ROTATION_DEGREES = 10         # light augmentation only

# --- Transfer-learning strategy ---------------------------------------------
# The naive full fine-tune overfit badly on 230 images (train AUC ~0.99,
# val AUC ~0.4). We instead FREEZE the ImageNet backbone and train only a small
# dropout+linear head on cached features. Far fewer trainable params -> much less
# overfitting, and feature caching makes 5-fold cross-validation cheap.
FREEZE_BACKBONE = True
DROPOUT = 0.5
N_AUG = 4                     # augmented feature copies per training image
FEATURE_DIM = 512            # ResNet18 penultimate layer width

# --- Cross-validation --------------------------------------------------------
N_FOLDS = 5                   # patient-grouped Stratified K-Fold for honest metrics

# --- Training (head only; trains in seconds on cached features) --------------
EPOCHS = 100                  # head epochs; best-epoch selected on validation AUC
BATCH_SIZE = 32              # used only for the one-off feature-extraction passes
LR = 1e-3                     # higher LR is fine for a single linear head
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0               # 0 is the safe, portable default on Windows

# --- Labels ------------------------------------------------------------------
# Index 0 = negative, index 1 = positive. Malignant is the positive class.
CLASS_NAMES = ["Benign/Normal", "Malignant"]
