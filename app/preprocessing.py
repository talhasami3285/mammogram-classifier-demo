"""In-memory decoding of DICOM / PNG / JPEG uploads + DICOM de-identification.

Privacy by design: everything operates on bytes / BytesIO. Nothing is ever written
to disk, and DICOM patient-identifying tags are stripped immediately on ingest.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image

# DICOM tags carrying protected health information (PHI). Stripped on ingest as our
# de-identification step (DICOM PS3.15 — common identifying attributes).
PHI_KEYWORDS = [
    "PatientName", "PatientID", "IssuerOfPatientID", "PatientBirthDate",
    "PatientBirthTime", "PatientSex", "PatientAge", "PatientAddress",
    "PatientTelephoneNumbers", "OtherPatientIDs", "OtherPatientNames",
    "PatientMotherBirthName", "ReferringPhysicianName",
    "ReferringPhysicianTelephoneNumbers", "PerformingPhysicianName",
    "NameOfPhysiciansReadingStudy", "OperatorsName", "InstitutionName",
    "InstitutionAddress", "InstitutionalDepartmentName", "StationName",
    "AccessionNumber", "StudyID", "DeviceSerialNumber",
]


def de_identify(ds) -> None:
    """Remove PHI tags + all private tags from a pydicom dataset, in place."""
    for kw in PHI_KEYWORDS:
        if kw in ds:
            del ds[kw]
    ds.remove_private_tags()


def _is_dicom(data: bytes, filename: str | None) -> bool:
    if len(data) > 132 and data[128:132] == b"DICM":
        return True
    return bool(filename and filename.lower().endswith(".dcm"))


def _load_dicom(data: bytes) -> np.ndarray:
    import pydicom
    try:                                              # pydicom >= 3.0 location
        from pydicom.pixels import apply_voi_lut
    except ImportError:                               # older pydicom fallback
        from pydicom.pixel_data_handlers.util import apply_voi_lut

    ds = pydicom.dcmread(BytesIO(data), force=True)
    de_identify(ds)                                   # strip PHI before any use
    arr = apply_voi_lut(ds.pixel_array, ds)           # apply windowing if present
    if str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = arr.max() - arr                          # invert so tissue is bright
    arr = arr.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
    return arr.astype(np.uint8)


def _pil_type(fmt: str | None) -> str:
    return {"JPEG": "jpeg", "PNG": "png"}.get((fmt or "").upper(), (fmt or "image").lower())


def load_image_from_bytes(data: bytes, filename: str | None = None):
    """Return (grayscale uint8 2-D array, input_type). Raises ValueError if invalid."""
    if _is_dicom(data, filename):
        return _load_dicom(data), "dicom"
    try:
        img = Image.open(BytesIO(data))
        img.load()
        return np.asarray(img.convert("L"), dtype=np.uint8), _pil_type(img.format)
    except Exception:
        # Some DICOMs lack the 'DICM' preamble — try once more as a last resort.
        try:
            return _load_dicom(data), "dicom"
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Unsupported or corrupt image: {exc}") from exc
