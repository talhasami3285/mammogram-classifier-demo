// Typed client for the FastAPI backend. Same-origin in production; proxied in dev.

export interface Region {
  x: number;
  y: number;
  size: number;
}

export interface PredictResult {
  prediction: string;
  label: number;
  confidence: number;
  malignant_probability: number;
  threshold: number;
  most_suspicious_region: Region | null;
  image_width: number;
  image_height: number;
  input_type: string;
  n_tiles_scanned: number;
}

/** Error carrying a user-presentable message (e.g. backend 400 detail). */
export class ApiError extends Error {}

/**
 * POST the file to /predict. Generous 60s timeout because tile-scan inference on a
 * free-tier CPU can take several seconds — we must not give up before the backend.
 */
export async function predict(file: File, timeoutMs = 60_000): Promise<PredictResult> {
  const form = new FormData();
  form.append("file", file);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch("/predict", { method: "POST", body: form, signal: controller.signal });
    if (!res.ok) {
      let detail = `Request failed (HTTP ${res.status}).`;
      try {
        const body = await res.json();
        if (body && typeof body.detail === "string") detail = body.detail;
      } catch {
        /* response had no JSON body */
      }
      throw new ApiError(detail);
    }
    return (await res.json()) as PredictResult;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError("The analysis timed out. Please try again.");
    }
    throw new ApiError("Could not reach the server. Check your connection and try again.");
  } finally {
    clearTimeout(timer);
  }
}
