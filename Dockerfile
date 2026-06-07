# syntax=docker/dockerfile:1
# Multi-stage build: compile the React frontend, then serve it + the FastAPI API
# from a single CPU-only Python image. Portable across Hugging Face Spaces (port
# 7860) and GCP Cloud Run (injects $PORT, e.g. 8080).

# ---- Stage 1: build the React/Vite frontend ----
FROM node:20-slim AS frontend
WORKDIR /build
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build                       # -> /build/dist

# ---- Stage 2: Python runtime ----
FROM python:3.11-slim
WORKDIR /app

# libgomp1 is required by PyTorch's CPU runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only Torch keeps the image ~1 GB instead of multi-GB CUDA.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.6.0 torchvision==0.21.0
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt

# App code + the attention-MIL model (self-contained: no downloads at runtime).
COPY app/ ./app/
COPY artifacts/model_mil.pt artifacts/deployment.json ./artifacts/
COPY --from=frontend /build/dist ./frontend/dist

# Run as a non-root user (Hugging Face Spaces best practice).
RUN useradd -m appuser && chown -R appuser /app
USER appuser

ENV PORT=7860
EXPOSE 7860
# Shell form so ${PORT} is expanded (HF -> 7860, Cloud Run -> 8080).
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}
