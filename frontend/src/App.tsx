import { useEffect, useState } from "react";
import { ApiError, predict, type PredictResult } from "./api";
import { DisclaimerBanner, DisclaimerFooter } from "./components/Disclaimer";
import { UploadZone } from "./components/UploadZone";
import { ImagePreview } from "./components/ImagePreview";
import { ResultCard } from "./components/ResultCard";

type Status = "idle" | "ready" | "loading" | "done" | "error";

function isPreviewable(file: File): boolean {
  return file.type === "image/png" || file.type === "image/jpeg";
}

function looksDicom(file: File): boolean {
  const name = file.name.toLowerCase();
  return file.type === "application/dicom" || name.endsWith(".dcm") || name.endsWith(".dicom");
}

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDicom, setIsDicom] = useState(false);
  const [status, setStatus] = useState<Status>("idle");
  const [result, setResult] = useState<PredictResult | null>(null);
  const [error, setError] = useState<string>("");

  // Clean up object URLs to avoid leaks.
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function onFile(selected: File) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    setIsDicom(looksDicom(selected));
    setPreviewUrl(isPreviewable(selected) ? URL.createObjectURL(selected) : null);
    setResult(null);
    setError("");
    setStatus("ready");
  }

  function reset() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
    setIsDicom(false);
    setResult(null);
    setError("");
    setStatus("idle");
  }

  async function analyze() {
    if (!file) return;
    setStatus("loading");
    setError("");
    setResult(null);
    try {
      const r = await predict(file);
      setResult(r);
      setStatus("done");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Unexpected error. Please try again.");
      setStatus("error");
    }
  }

  return (
    <div className="page">
      <header className="header">
        <h1>Mammogram Screening Aid</h1>
        <p className="subtitle">Malignant vs Benign/Normal — research demonstration</p>
      </header>

      <DisclaimerBanner />

      <main className="card">
        {file ? (
          <ImagePreview
            previewUrl={previewUrl}
            isDicom={isDicom}
            fileName={file.name}
            result={result}
          />
        ) : (
          <UploadZone onFile={onFile} />
        )}

        {file && (
          <div className="controls">
            <button
              className="btn btn-primary"
              onClick={analyze}
              disabled={status === "loading"}
            >
              {status === "loading" ? "Analyzing…" : status === "done" ? "Re-analyze" : "Analyze"}
            </button>
            <button className="btn btn-secondary" onClick={reset} disabled={status === "loading"}>
              Choose another
            </button>
          </div>
        )}

        {status === "loading" && (
          <div className="loading" role="status">
            <span className="spinner" aria-hidden /> Scanning the image…
          </div>
        )}

        {status === "error" && (
          <div className="error-box" role="alert">
            {error}
          </div>
        )}

        {status === "done" && result && <ResultCard result={result} />}
      </main>

      <DisclaimerFooter />
    </div>
  );
}
