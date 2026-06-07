---
title: Mammogram Screening Aid
emoji: 🩺
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Mammogram Screening Aid (Research Demo)

A binary mammogram classifier — **Malignant vs Benign/Normal** — with a FastAPI
backend and a React (Vite) frontend, served as a single Docker container.

> ⚠️ **Research & screening-aid demonstration only. Not a medical device and not for
> clinical diagnosis. Predictions are frequently wrong** (see *Honest performance*).

**🔗 Live demo:** https://talhasa3285-mammogram-screening-aid.hf.space
**📄 Technical report:** [`report/technical_report.pdf`](report/technical_report.pdf)

---

## 1. Overview
Upload a mammogram (**PNG, JPEG, or uncompressed DICOM**) and the app returns a
binary classification (**Malignant** = positive vs **Benign/Normal** = negative), a
confidence score, and a highlighted *most-suspicious region*. Uploads are processed
**in memory and never stored**; DICOM patient tags are stripped on ingest.

## 2. Architecture
```
 Browser
   │  (HTTPS, same origin)
   ▼
┌──────────────────────────── Docker container ────────────────────────────┐
│  FastAPI (uvicorn)                                                         │
│   ├─ GET /            → serves the built React SPA (static files)          │
│   ├─ GET /health      → liveness + active threshold                        │
│   ├─ POST /predict    → decode → de-identify → tile-scan → classify        │
│   └─ GET /docs        → OpenAPI / Swagger                                  │
│                                                                            │
│  Model: ResNet18 (ImageNet) tile features → gated attention-MIL head       │
│         (whole mammogram is tiled; the head weighs all tiles together)     │
└────────────────────────────────────────────────────────────────────────────┘
   Frontend built (Node stage) → static dist copied into the Python image.
   Deployed on Hugging Face Spaces (Docker SDK); Dockerfile is Cloud-Run-portable.
```

## 3. Repository structure
```
training/            ML pipeline (patch CV): config, data, model, evaluate, train
train_mil.py         attention-MIL whole-image model training (deployed model)
calibrate.py         whole-image threshold calibration (legacy max-pool baseline)
app/                 FastAPI backend (inference, preprocessing, schemas, main)
frontend/            React + Vite + TypeScript UI
artifacts/           model_mil.pt (deployed), metrics.json, deployment.json, figures
samples/             labeled example mammograms (mdb023_malignant, mdb001_benign, mdb003_normal)
report/              technical report + figure/report generators
Dockerfile           multi-stage build (Node → CPU-Python)
deploy_hf.py         push to Hugging Face Spaces (reads .env)
requirements.txt     full deps (training + dev); requirements-runtime.txt = serving only
```

## 4. Prerequisites
- **Docker** (simplest), **or** for local dev: **Python 3.11+** and **Node 20+**.

## 5. Build, configure, run

### Option A — Docker (recommended)
```bash
docker build -t mammo-app .
docker run --rm -p 7860:7860 mammo-app
# open http://localhost:7860
```

### Option B — Local development
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
# build the frontend (outputs frontend/dist, served by FastAPI)
cd frontend && npm install && npm run build && cd ..
# run the app (UI + API on one origin)
.venv/Scripts/python -m uvicorn app.main:app --port 8000
# open http://localhost:8000
```
For a hot-reload UI during development: `cd frontend && npm run dev` (proxies API to :8000).

### Reproduce model training
```bash
.venv/Scripts/python training/train.py   # ROI patch model + 5-fold CV  → artifacts/metrics.json
.venv/Scripts/python train_mil.py        # attention-MIL whole-image model → artifacts/model_mil.pt
```
The dataset (mini-MIAS) downloads automatically via `kagglehub` (`kmader/mias-mammography`).

### Deploy to Hugging Face Spaces
```bash
cp .env.example .env           # then fill in HF_TOKEN (write) and HF_USER
.venv/Scripts/python -m pip install huggingface_hub
.venv/Scripts/python deploy_hf.py
```

## 6. API
| Method | Path | Description |
|---|---|---|
| GET | `/health` | `{status, model_loaded, version, threshold}` |
| POST | `/predict` | multipart `file` → classification payload |
| GET | `/docs` | interactive Swagger UI |

Example:
```bash
curl -F "file=@samples/mdb023_malignant.png" http://localhost:8000/predict
```
```json
{
  "prediction": "Malignant", "label": 1, "confidence": 0.556,
  "malignant_probability": 0.556, "threshold": 0.294,
  "most_suspicious_region": {"x": 582, "y": 0, "size": 256},
  "image_width": 1024, "image_height": 1024,
  "input_type": "png", "n_tiles_scanned": 30
}
```

## 7. Honest performance
| Level | What it measures | ROC AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| **Patch-level** (CV) | lesion-centered crops | **0.68 ± 0.05** | 0.49 | 0.77 |
| **Whole-image** (deployed, CV) | full mammogram via tile-scan + attention-MIL | **0.557** | **0.135** | 0.919 |

**The deployed whole-image model is near-chance (AUC ≈ 0.56) with very low
sensitivity (0.135) — it is *not* clinically usable.** The patch-level component is
stronger (0.68), but that figure does **not** represent deployment performance. The
full methodology, the class-imbalance / "accuracy trap" discussion, and the privacy
framework are in [`report/technical_report.pdf`](report/technical_report.pdf).

## 8. Privacy & security
- **In transit:** HTTPS/TLS (provided by Hugging Face Spaces).
- **At rest:** uploads are processed **in memory** (`BytesIO`) and **never written to
  disk**; no image content or PHI is logged.
- **De-identification:** DICOM patient-identifying tags (name, ID, DOB, etc.) and all
  private tags are stripped on ingest.
- Aligned with the **Saudi PDPL** (data minimization, storage limitation, purpose
  limitation, security safeguards) — see the report.

## 9. Documented limitations
- Whole-image AUC ≈ 0.56 (near-chance); **low sensitivity → not a usable screening tool.**
- Trained on **mini-MIAS** (322 images, ~52 malignant) — too small for robust metrics.
- **Compressed (JPEG) DICOM is not supported** in the live demo (codec omitted to
  resolve a numpy version conflict); PNG, JPEG, and uncompressed DICOM work.

## 10. License
MIT.
