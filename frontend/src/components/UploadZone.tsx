import { useRef, useState } from "react";

interface Props {
  onFile: (file: File) => void;
  disabled?: boolean;
}

// Permissive on purpose: DICOM files often have no extension and an unreliable MIME
// type, so we never block here — the backend validates and returns a clean error.
export function UploadZone({ onFile, disabled }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  function handleFiles(files: FileList | null) {
    if (files && files.length > 0) onFile(files[0]);
  }

  return (
    <div
      className={`upload-zone${dragOver ? " drag-over" : ""}${disabled ? " disabled" : ""}`}
      onClick={() => !disabled && inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        if (!disabled) handleFiles(e.dataTransfer.files);
      }}
      role="button"
      tabIndex={0}
      aria-label="Upload a mammogram image"
      onKeyDown={(e) => {
        if ((e.key === "Enter" || e.key === " ") && !disabled) inputRef.current?.click();
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".dcm,.dicom,image/png,image/jpeg,application/dicom"
        hidden
        onChange={(e) => handleFiles(e.target.files)}
      />
      <div className="upload-icon" aria-hidden>⬆</div>
      <p className="upload-title">Drag &amp; drop a mammogram here</p>
      <p className="upload-sub">or click to browse — PNG, JPEG, or DICOM</p>
    </div>
  );
}
