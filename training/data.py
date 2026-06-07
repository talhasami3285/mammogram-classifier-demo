"""Dataset acquisition, label building, patient-grouped splitting, and transforms.

Responsibilities
----------------
1. ensure_dataset()  -> download/extract mini-MIAS (with manual-placement fallback)
2. load_records()    -> parse Info.txt into per-image binary labels + patient groups
3. make_splits()     -> patient-grouped stratified split (with label-stratified fallback)
4. MiasDataset / build_transforms() -> feed images to the model

mini-MIAS is 322 grayscale PGM images at 1024x1024. There is NO DICOM here — DICOM
ingest is a Phase 2 concern. Labels come from Info.txt, whose severity field is:
    'M' = malignant, 'B' = benign, (absent) = normal.
"""

from __future__ import annotations

import re
import shutil
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import config

# Acquisition strategy (in order):
#   1. already present in data/mias/  -> use it
#   2. a manually-placed all-mias.tar.gz -> extract it (no network)
#   3. kagglehub (PRIMARY automated source) -> pulls the canonical 322-image
#      kmader/mias-mammography set anonymously; Kaggle is broadly reachable.
#   4. direct download from the official Essex/PEIPA host -> extract
#   5. give up with manual-placement instructions
# Privacy note: this only fetches the public research dataset; no user data.
KAGGLE_DATASET = "kmader/mias-mammography"
DATASET_URLS = [
    "https://peipa.essex.ac.uk/pix/mias/all-mias.tar.gz",
    "http://peipa.essex.ac.uk/pix/mias/all-mias.tar.gz",
]
ARCHIVE_NAME = "all-mias.tar.gz"
INFO_NAME = "Info.txt"
REF_RE = re.compile(r"^mdb(\d{3})$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Dataset acquisition
# ---------------------------------------------------------------------------
def _scan(directory: Path):
    """Return ({ref: pgm_path}, info_path|None) by scanning a directory tree."""
    pgms: dict[str, Path] = {}
    info_path = None
    for p in directory.rglob("*"):
        if p.is_file():
            if p.suffix.lower() == ".pgm":
                pgms[p.stem.lower()] = p
            elif p.name.lower() == INFO_NAME.lower():
                info_path = p
    return pgms, info_path


def _download(url: str, dest: Path) -> bool:
    print(f"  trying {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(dest, "wb") as fh:
            total = int(resp.headers.get("Content-Length", 0))
            read = 0
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)
                read += len(chunk)
                if total:
                    pct = 100 * read / total
                    print(f"\r  downloading… {read/1e6:5.1f} MB ({pct:4.1f}%)", end="")
        print()
        return dest.exists() and dest.stat().st_size > 0
    except Exception as exc:  # noqa: BLE001 - we want any failure to fall through
        print(f"\n  failed: {exc}")
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


def _extract(archive: Path, dest: Path) -> None:
    print(f"  extracting {archive.name} -> {dest}")
    with tarfile.open(archive, "r:*") as tar:
        # filter='data' is the safe extraction mode (required on Python 3.12+).
        tar.extractall(dest, filter="data")


def _manual_help() -> str:
    return (
        "\nCould not obtain mini-MIAS automatically.\n"
        "MANUAL FALLBACK: download 'all-mias.tar.gz' from either\n"
        "    https://www.kaggle.com/datasets/kmader/mias-mammography  (file: all-mias.tar.gz)\n"
        "    http://peipa.essex.ac.uk/pix/mias/all-mias.tar.gz\n"
        f"and place it (or the extracted .pgm files + Info.txt) into:\n"
        f"    {config.DATA_DIR}\n"
        "then re-run training. Nothing else is required."
    )


def _have_data(directory: Path) -> bool:
    pgms, info = _scan(directory)
    return len(pgms) >= config.EXPECTED_TOTAL_IMAGES and info is not None


def _find_local_archive(data_dir: Path) -> Path | None:
    """Return a manually-placed all-mias.tar.gz if one exists nearby."""
    for c in (data_dir / ARCHIVE_NAME, config.ROOT / ARCHIVE_NAME, data_dir.parent / ARCHIVE_NAME):
        if c.exists() and c.stat().st_size > 0:
            return c
    return None


def _populate_from(src_dir: Path, data_dir: Path) -> None:
    """Copy all .pgm images + an Info.txt from a source tree into data_dir."""
    src_pgms, src_info = _scan(src_dir)
    for ref, path in src_pgms.items():
        dest = data_dir / f"{ref}.pgm"
        if not dest.exists():
            shutil.copy2(path, dest)
    if src_info is not None and not (data_dir / INFO_NAME).exists():
        shutil.copy2(src_info, data_dir / INFO_NAME)


def _try_kagglehub(data_dir: Path) -> bool:
    """Pull the canonical kmader/mias-mammography set via kagglehub (anonymous)."""
    try:
        import kagglehub
    except ImportError:
        print("  kagglehub not installed; skipping Kaggle source.")
        return False
    try:
        print(f"  pulling '{KAGGLE_DATASET}' via kagglehub…")
        path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    except Exception as exc:  # noqa: BLE001 - any auth/network failure -> fall through
        print(f"  kagglehub failed: {exc}")
        return False
    # The kmader set ships either loose .pgm + Info.txt or an all-mias.tar.gz.
    tarball = next(iter(path.rglob(ARCHIVE_NAME)), None)
    if tarball is not None:
        _extract(tarball, data_dir)
    _populate_from(path, data_dir)
    return _have_data(data_dir)


def ensure_dataset() -> Path:
    """Make sure data/mias/ holds the images + Info.txt. Returns the data dir."""
    data_dir = config.DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. already present
    if _have_data(data_dir):
        pgms, _ = _scan(data_dir)
        print(f"Dataset already present: {len(pgms)} images, Info.txt found.")
        return data_dir

    # 2. manually-placed archive (fully offline)
    archive = _find_local_archive(data_dir)
    if archive is not None:
        print(f"Using local archive: {archive}")
        _extract(archive, data_dir)
        if _have_data(data_dir):
            print(f"Dataset ready from local archive ({len(_scan(data_dir)[0])} images).")
            return data_dir

    # 3. kagglehub (primary automated source)
    print("Acquiring mini-MIAS via kagglehub…")
    if _try_kagglehub(data_dir):
        print(f"Dataset ready from Kaggle ({len(_scan(data_dir)[0])} images).")
        return data_dir

    # 4. official Essex/PEIPA host
    print("Trying official Essex/PEIPA host…")
    if any(_download(url, data_dir / ARCHIVE_NAME) for url in DATASET_URLS):
        _extract(data_dir / ARCHIVE_NAME, data_dir)
        if _have_data(data_dir):
            print(f"Dataset ready from Essex ({len(_scan(data_dir)[0])} images).")
            return data_dir

    # 5. give up with instructions
    raise RuntimeError(_manual_help())


# ---------------------------------------------------------------------------
# 2. Label building
# ---------------------------------------------------------------------------
@dataclass
class Record:
    ref: str        # e.g. "mdb015"
    path: Path      # path to the .pgm
    label: int      # 1 = malignant, 0 = benign/normal
    group: int      # patient id (left/right pair share a group)


def _patient_group(ref: str) -> int:
    """mini-MIAS stores consecutive refs as the left/right pair of one patient
    (mdb001 & mdb002 -> patient 1, mdb003 & mdb004 -> patient 2, ...)."""
    num = int(ref[3:])
    return (num + 1) // 2


def parse_labels(info_path: Path) -> dict[str, int]:
    """Parse Info.txt into {ref: is_malignant}. An image with multiple abnormality
    lines is deduplicated and labelled malignant if ANY of its lines is 'M'."""
    labels: dict[str, int] = {}
    for raw in info_path.read_text(errors="ignore").splitlines():
        parts = raw.split()
        if not parts or not REF_RE.match(parts[0]):
            continue
        ref = parts[0].lower()
        # severity is the 4th token when present ('B'/'M'); NORM lines have none.
        severity = parts[3].upper() if len(parts) >= 4 else ""
        is_malignant = 1 if severity == "M" else 0
        # OR-combine across multiple entries for the same image.
        labels[ref] = max(labels.get(ref, 0), is_malignant)
    return labels


def load_records() -> list[Record]:
    """Acquire the dataset, parse labels, attach paths + patient groups."""
    data_dir = ensure_dataset()
    pgms, info = _scan(data_dir)
    labels = parse_labels(info)

    records: list[Record] = []
    for ref, is_mal in labels.items():
        path = pgms.get(ref)
        if path is None:
            continue  # label without an image file; skip defensively
        records.append(Record(ref=ref, path=path, label=is_mal, group=_patient_group(ref)))
    records.sort(key=lambda r: r.ref)

    n_mal = sum(r.label for r in records)
    n_neg = len(records) - n_mal
    print(f"Parsed {len(records)} labelled images: {n_mal} malignant, {n_neg} negative.")
    if abs(n_mal - config.EXPECTED_MALIGNANT) > 10:
        print(
            f"  WARNING: malignant count {n_mal} differs notably from the expected "
            f"~{config.EXPECTED_MALIGNANT}. Check Info.txt parsing.",
            file=sys.stderr,
        )
    return records


# ---------------------------------------------------------------------------
# 3. Splitting
# ---------------------------------------------------------------------------
def _counts(records, idx):
    y = np.array([records[i].label for i in idx])
    return int(y.sum()), int(len(y) - y.sum())


def grouped_stratified_folds(records: list[Record], n_splits: int, seed: int):
    """Patient-grouped Stratified K-Fold. Returns list of (trainval_idx, test_idx).
    No patient appears in more than one fold's test set (leakage-safe)."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.array([r.label for r in records])
    groups = np.array([r.group for r in records])
    idx = np.arange(len(records))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(idx[tr], idx[te]) for tr, te in sgkf.split(idx, y, groups)]


def carve_val(records: list[Record], subset_idx, seed: int, val_fraction: float):
    """Split a subset of indices into (train, val), patient-grouped + stratified."""
    from sklearn.model_selection import StratifiedGroupKFold

    subset_idx = np.asarray(subset_idx)
    y = np.array([records[i].label for i in subset_idx])
    g = np.array([records[i].group for i in subset_idx])
    n = max(2, round(1 / val_fraction))
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    tr_rel, val_rel = next(sgkf.split(subset_idx, y, g))
    return subset_idx[tr_rel], subset_idx[val_rel]


def make_splits(records: list[Record], seed: int):
    """Return (train_idx, val_idx, test_idx, strategy_description).

    Primary: StratifiedGroupKFold so no patient appears in two splits AND class
    balance is preserved. Fallback: label-stratified split if grouping leaves too
    few malignant test cases to be meaningful.
    """
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split

    y = np.array([r.label for r in records])
    groups = np.array([r.group for r in records])
    idx = np.arange(len(records))

    # --- attempt patient-grouped stratified split ---------------------------
    try:
        n_test = max(2, round(1 / config.TEST_FRACTION))           # ~7 folds -> ~15%
        sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
        trainval_rel, test_rel = next(sgkf.split(idx, y, groups))
        trainval_idx, test_idx = idx[trainval_rel], idx[test_rel]

        # carve validation (~15% of total) out of the train+val pool
        val_share = config.VAL_FRACTION / (1 - config.TEST_FRACTION)
        n_val = max(2, round(1 / val_share))                       # ~6 folds -> ~17%
        sgkf2 = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed)
        y_tv, g_tv = y[trainval_idx], groups[trainval_idx]
        tr_rel, val_rel = next(sgkf2.split(trainval_idx, y_tv, g_tv))
        train_idx, val_idx = trainval_idx[tr_rel], trainval_idx[val_rel]

        mal_test, _ = _counts(records, test_idx)
        if mal_test < config.MIN_MALIGNANT_TEST:
            raise ValueError(
                f"grouped split left only {mal_test} malignant test cases "
                f"(< {config.MIN_MALIGNANT_TEST})"
            )
        strategy = (
            "patient-grouped stratified split (StratifiedGroupKFold) — no patient's "
            "left/right images appear in more than one split, preventing patient-level "
            "data leakage."
        )
        return train_idx, val_idx, test_idx, strategy

    except Exception as exc:  # noqa: BLE001 - fall back deterministically
        print(f"  grouped split not used ({exc}); falling back to label-stratified.")

    # --- fallback: label-stratified split (ignores patient grouping) ---------
    train_idx, test_idx = train_test_split(
        idx, test_size=config.TEST_FRACTION, stratify=y, random_state=seed
    )
    val_share = config.VAL_FRACTION / (1 - config.TEST_FRACTION)
    train_idx, val_idx = train_test_split(
        train_idx, test_size=val_share, stratify=y[train_idx], random_state=seed
    )
    strategy = (
        "label-stratified split (FALLBACK) — used because the patient-grouped split "
        "left too few malignant cases in the test set to be meaningful. Note: this "
        "does not enforce patient-level separation."
    )
    return train_idx, val_idx, test_idx, strategy


# ---------------------------------------------------------------------------
# 4. Torch dataset + transforms
# ---------------------------------------------------------------------------
def build_transforms(train: bool):
    """ImageNet-style preprocessing. Light augmentation on the training set only."""
    steps = [transforms.Resize((config.IMG_SIZE, config.IMG_SIZE))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(config.ROTATION_DEGREES),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ]
    return transforms.Compose(steps)


class MiasDataset(Dataset):
    def __init__(self, records: list[Record], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        r = self.records[i]
        # Grayscale PGM -> 3-channel RGB (ResNet/ImageNet expects 3 channels).
        img = Image.open(r.path).convert("RGB")
        return self.transform(img), r.label


# ---------------------------------------------------------------------------
# 5. ROI patch extraction (the approach that actually works on mini-MIAS)
# ---------------------------------------------------------------------------
@dataclass
class PatchRecord:
    ref: str
    path: Path
    label: int                 # 1 = malignant, 0 = benign/normal
    group: int                 # patient id (kept together across CV folds)
    center_rc: tuple[int, int] # (row, col) crop centre in array coordinates
    size: int                  # crop window size in original pixels
    kind: str                  # 'M', 'B', or 'normal'


def parse_entries(info_path: Path):
    """Parse Info.txt preserving per-lesion coords.

    Returns (entries, norm_refs, all_refs) where entries is a list of
    (ref, severity, x, y, radius) for abnormal lines (x/y/radius may be None when
    the line lacks coordinates, e.g. mdb216)."""
    entries, norm_refs, all_refs = [], set(), set()
    for raw in info_path.read_text(errors="ignore").splitlines():
        parts = raw.split()
        if not parts or not REF_RE.match(parts[0]):
            continue
        ref = parts[0].lower()
        all_refs.add(ref)
        cls = parts[2].upper() if len(parts) >= 3 else ""
        severity = parts[3].upper() if len(parts) >= 4 else ""
        if cls == "NORM" or severity == "":
            norm_refs.add(ref)
            continue
        x = y = r = None
        if len(parts) >= 7:
            try:
                x, y, r = int(parts[4]), int(parts[5]), int(parts[6])
            except ValueError:
                x = y = r = None
        entries.append((ref, severity, x, y, r))
    return entries, norm_refs, all_refs


def _breast_centroid(path: Path) -> tuple[int, int]:
    """Centroid (row, col) of the breast tissue (foreground) in an image."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"))
    mask = arr > config.NORMAL_FG_THRESHOLD
    if not mask.any():
        h, w = arr.shape
        return (h // 2, w // 2)
    rows, cols = np.nonzero(mask)
    return (int(rows.mean()), int(cols.mean()))


def _lesion_center(path: Path, x, y) -> tuple[int, int]:
    """Convert mini-MIAS (x from left, y from bottom) to array (row, col).
    Falls back to the breast centroid when coordinates are missing."""
    if x is None or y is None:
        return _breast_centroid(path)
    with Image.open(path) as im:
        _, h = im.size  # PIL size is (width, height)
    return (h - int(y), int(x))


def build_patch_records() -> list[PatchRecord]:
    """Acquire the dataset and build lesion/tissue patch records.

    Multiple slightly-offset crops per lesion increase the positive count without
    introducing scale leakage (all crops share one fixed PATCH_SIZE)."""
    data_dir = ensure_dataset()
    pgms, info = _scan(data_dir)
    entries, norm_refs, all_refs = parse_entries(info)

    m_offsets = [(0, 0), (-20, -20), (20, 20)]   # 3 crops per malignant lesion
    b_offsets = [(0, 0), (15, -15)]              # 2 crops per benign lesion
    records: list[PatchRecord] = []

    for ref, severity, x, y, r in entries:
        path = pgms.get(ref)
        if path is None:
            continue
        label = 1 if severity == "M" else 0
        row, col = _lesion_center(path, x, y)
        offsets = m_offsets if severity == "M" else b_offsets
        for dr, dc in offsets:
            records.append(PatchRecord(ref, path, label, _patient_group(ref),
                                       (row + dr, col + dc), config.PATCH_SIZE,
                                       "M" if severity == "M" else "B"))

    for ref in sorted(norm_refs):
        path = pgms.get(ref)
        if path is None:
            continue
        records.append(PatchRecord(ref, path, 0, _patient_group(ref),
                                   _breast_centroid(path), config.PATCH_SIZE, "normal"))

    n_pos = sum(p.label for p in records)
    kinds = {k: sum(1 for p in records if p.kind == k) for k in ("M", "B", "normal")}
    print(f"Built {len(records)} patches from {len(all_refs)} images: "
          f"{n_pos} malignant, {len(records) - n_pos} negative "
          f"(crops: M={kinds['M']}, B={kinds['B']}, normal={kinds['normal']}).")
    return records


class PatchDataset(Dataset):
    """Crops a fixed-size window around each record's centre, then transforms it."""

    def __init__(self, records: list[PatchRecord], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        r = self.records[i]
        with Image.open(r.path) as im:
            img = im.convert("L")
            w, h = img.size
            half = r.size // 2
            row = min(max(r.center_rc[0], half), h - half)
            col = min(max(r.center_rc[1], half), w - half)
            patch = img.crop((col - half, row - half, col + half, row + half)).convert("RGB")
        return self.transform(patch), r.label
