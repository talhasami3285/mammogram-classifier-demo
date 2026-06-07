"""Automated backend tests (FastAPI TestClient).

Covers: /health, /predict on PNG and synthetic DICOM, DICOM de-identification,
oversized-upload rejection, and malformed-input handling. No network or disk writes.
"""

from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config, preprocessing
from app.main import app

client = TestClient(app)


def _png_bytes(size=600) -> bytes:
    """A fake mammogram: dark background + a bright breast region with a blob."""
    arr = np.zeros((size, size), dtype=np.uint8)
    arr[100:500, 100:500] = 90                      # breast tissue
    arr[250:350, 250:350] = 200                      # a bright lesion-like blob
    buf = BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _dicom_bytes() -> bytes:
    """A minimal uncompressed DICOM carrying fake PHI, for round-trip + de-id tests."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian

    ds = Dataset()
    ds.PatientName = "DOE^JANE"
    ds.PatientID = "SECRET-123"
    ds.PatientBirthDate = "19800101"
    ds.Rows = ds.Columns = 256
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    px = np.zeros((256, 256), dtype=np.uint16)
    px[80:176, 80:176] = 4000
    ds.PixelData = px.tobytes()

    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    ds.file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5"
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    buf = BytesIO()
    pydicom.dcmwrite(buf, ds, write_like_original=False)
    return buf.getvalue()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert 0.0 <= body["threshold"] <= 1.0


def test_predict_png():
    r = client.post("/predict", files={"file": ("scan.png", _png_bytes(), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] in ("Malignant", "Benign/Normal")
    assert body["label"] in (0, 1)
    assert 0.0 <= body["confidence"] <= 1.0
    assert 0.0 <= body["malignant_probability"] <= 1.0
    assert body["image_width"] == 600 and body["image_height"] == 600
    assert body["input_type"] == "png"
    assert body["most_suspicious_region"]["size"] > 0
    assert body["n_tiles_scanned"] >= 1


def test_predict_dicom_and_deid():
    r = client.post("/predict", files={"file": ("scan.dcm", _dicom_bytes(), "application/dicom")})
    assert r.status_code == 200, r.text
    assert r.json()["input_type"] == "dicom"


def test_deidentify_strips_phi():
    import pydicom
    ds = pydicom.dcmread(BytesIO(_dicom_bytes()), force=True)
    assert "PatientName" in ds and "PatientID" in ds
    preprocessing.de_identify(ds)
    for kw in ("PatientName", "PatientID", "PatientBirthDate"):
        assert kw not in ds, f"{kw} was not stripped"


def test_rejects_garbage():
    r = client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_rejects_empty():
    r = client.post("/predict", files={"file": ("x.png", b"", "image/png")})
    assert r.status_code == 400


def test_rejects_oversized(monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    big = _png_bytes(700)
    assert len(big) > 1000
    r = client.post("/predict", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 400
