import { useEffect, useRef, useState } from "react";
import type { PredictResult } from "../api";

interface Props {
  previewUrl: string | null;
  isDicom: boolean;
  fileName: string;
  result: PredictResult | null;
}

export function ImagePreview({ previewUrl, isDicom, fileName, result }: Props) {
  const imgRef = useRef<HTMLImageElement>(null);
  const [disp, setDisp] = useState<{ w: number; h: number } | null>(null);

  function measure() {
    const el = imgRef.current;
    if (el) setDisp({ w: el.clientWidth, h: el.clientHeight });
  }

  useEffect(() => {
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, []);
  useEffect(() => {
    measure();
  }, [previewUrl, result]);

  const region = result?.most_suspicious_region ?? null;

  // Scale the region (original-image pixels) onto the rendered preview size.
  let box: { left: number; top: number; w: number; h: number } | null = null;
  if (previewUrl && region && result && disp && result.image_width > 0 && result.image_height > 0) {
    const sx = disp.w / result.image_width;
    const sy = disp.h / result.image_height;
    box = { left: region.x * sx, top: region.y * sy, w: region.size * sx, h: region.size * sy };
  }

  if (!previewUrl) {
    return (
      <div className="preview">
        <div className="preview-placeholder">
          <div className="ph-icon" aria-hidden>🗎</div>
          <p className="ph-title">{isDicom ? "DICOM file selected" : "File selected"}</p>
          <p className="ph-sub">{fileName}</p>
          <p className="ph-note">In-browser preview is not available for DICOM.</p>
          {region && (
            <p className="ph-region">
              Most suspicious region: x={region.x}, y={region.y}, {region.size}px
            </p>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="preview">
      <div className="preview-frame">
        <img ref={imgRef} src={previewUrl} alt="Mammogram preview" onLoad={measure} />
        {box && (
          <div
            className="region-box"
            style={{ left: box.left, top: box.top, width: box.w, height: box.h }}
            title="Most suspicious region"
          >
            <span className="region-label">suspicious region</span>
          </div>
        )}
      </div>
      <p className="preview-caption">{fileName}</p>
    </div>
  );
}
