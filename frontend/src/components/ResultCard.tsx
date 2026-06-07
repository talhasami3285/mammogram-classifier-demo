import type { PredictResult } from "../api";

// Calm, factual presentation. No triumphant styling — the model's reliability is
// limited, so we never visually overstate certainty.
export function ResultCard({ result }: { result: PredictResult }) {
  const isMalignant = result.label === 1;
  const confidencePct = Math.round(result.confidence * 100);
  const malignantPct = Math.round(result.malignant_probability * 100);

  return (
    <section className="result-card" aria-live="polite">
      <div className="result-row">
        <span className="result-label">Classification</span>
        <span className={`result-tag ${isMalignant ? "tag-malignant" : "tag-negative"}`}>
          {result.prediction}
        </span>
      </div>

      <div className="confidence">
        <div className="confidence-head">
          <span>Confidence</span>
          <span>{confidencePct}%</span>
        </div>
        <div
          className="confidence-track"
          role="progressbar"
          aria-valuenow={confidencePct}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          <div
            className={`confidence-fill ${isMalignant ? "fill-malignant" : "fill-negative"}`}
            style={{ width: `${confidencePct}%` }}
          />
        </div>
      </div>

      <dl className="result-details">
        <div><dt>Malignant probability</dt><dd>{malignantPct}%</dd></div>
        <div><dt>Decision threshold</dt><dd>{Math.round(result.threshold * 100)}%</dd></div>
        <div><dt>Regions scanned</dt><dd>{result.n_tiles_scanned}</dd></div>
        <div><dt>Input format</dt><dd>{result.input_type.toUpperCase()}</dd></div>
      </dl>

      <p className="result-caption">
        Indicative only — this proof-of-concept has limited reliability and may be wrong.
      </p>
    </section>
  );
}
