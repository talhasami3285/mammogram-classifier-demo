"""FastAPI application: /health, /predict, auto Swagger docs, and a static-files
mount stub for the Phase 3 React build."""

from __future__ import annotations

import json

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import config, inference, preprocessing
from .schemas import HealthResponse, PredictResponse

app = FastAPI(
    title="Mammogram Classifier API",
    description="Upload a mammogram (DICOM, PNG, or JPEG) to get a Malignant vs "
                "Benign/Normal classification with a confidence score.",
    version=config.VERSION,
)

# Allow the (separately served) frontend during development.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# Loaded once at startup.
MODEL = CKPT = TRANSFORM = None
THRESHOLD = 0.5
DEVICE = "cpu"


def _ensure_loaded() -> None:
    """Load the model + calibrated threshold once. Idempotent so it works both as a
    startup event and when called eagerly (e.g. under TestClient without lifespan)."""
    global MODEL, CKPT, TRANSFORM, THRESHOLD
    if MODEL is not None:
        return
    # Prefer the attention-MIL whole-image model; fall back to the patch model.
    model_path = config.MIL_MODEL_PATH if config.MIL_MODEL_PATH.exists() else config.MODEL_PATH
    MODEL, CKPT = inference.load_model(model_path, DEVICE)
    TRANSFORM = inference.build_transform(CKPT)
    # Prefer the calibrated whole-image threshold; fall back to the model's own.
    THRESHOLD = float(CKPT.get("operating_threshold", 0.5))
    if config.DEPLOYMENT_PATH.exists():
        dep = json.loads(config.DEPLOYMENT_PATH.read_text())
        THRESHOLD = float(dep.get("whole_image_threshold", THRESHOLD))


_ensure_loaded()  # load eagerly at import (works under uvicorn and TestClient alike)


@app.middleware("http")
async def _limit_body_size(request: Request, call_next):
    """Reject oversized uploads early (protects memory on free-tier hosting)."""
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > config.MAX_UPLOAD_BYTES:
        return JSONResponse(status_code=400,
                            content={"detail": f"File too large (max {config.MAX_UPLOAD_MB} MB)."})
    return await call_next(request)


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=MODEL is not None,
                          version=config.VERSION, threshold=THRESHOLD)


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(400, f"File too large (max {config.MAX_UPLOAD_MB} MB).")
    if not data:
        raise HTTPException(400, "Empty file.")
    try:
        image, input_type = preprocessing.load_image_from_bytes(data, file.filename)
    except ValueError:
        raise HTTPException(400, "Unsupported or corrupt image. Upload DICOM, PNG, or JPEG.")

    predict_fn = (inference.predict_image_mil
                  if CKPT.get("arch") == "mil_resnet18" else inference.predict_image)
    result = predict_fn(
        image, MODEL, TRANSFORM, CKPT, THRESHOLD, DEVICE,
        fg_threshold=config.FG_THRESHOLD, stride=config.TILE_STRIDE,
        max_tiles=config.MAX_TILES, min_fg=config.TILE_MIN_FOREGROUND,
    )
    result["input_type"] = input_type
    return PredictResponse(**result)


# --- Frontend (Phase 3) -----------------------------------------------------
if config.STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(config.STATIC_DIR), html=True), name="static")
else:
    @app.get("/", include_in_schema=False)
    def _root() -> RedirectResponse:
        return RedirectResponse(url="/docs")
