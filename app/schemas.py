"""Typed response models — these also drive the auto-generated Swagger docs."""

from typing import Optional

from pydantic import BaseModel, Field


class Region(BaseModel):
    x: int = Field(..., description="Left coordinate of the most suspicious tile (px).")
    y: int = Field(..., description="Top coordinate of the most suspicious tile (px).")
    size: int = Field(..., description="Tile side length in original-image pixels.")


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    version: str
    threshold: float = Field(..., description="Operating threshold used by /predict.")


class PredictResponse(BaseModel):
    prediction: str = Field(..., description='"Malignant" or "Benign/Normal".')
    label: int = Field(..., description="1 = malignant (positive), 0 = benign/normal.")
    confidence: float = Field(..., description="Confidence in the reported class (0-1).")
    malignant_probability: float = Field(..., description="Max malignant prob across tiles.")
    threshold: float = Field(..., description="Decision threshold applied.")
    most_suspicious_region: Optional[Region] = Field(
        None, description="Tile with the highest malignant probability (for UI overlay)."
    )
    image_width: int = Field(..., description="Original image width in pixels.")
    image_height: int = Field(..., description="Original image height in pixels.")
    input_type: str = Field(..., description="Detected input format: dicom, png, or jpeg.")
    n_tiles_scanned: int = Field(..., description="Number of tiles evaluated.")
