"""Number-plate image preprocessing and optional EasyOCR recognition."""

import re

import cv2
import numpy as np


class OCRUnavailableError(RuntimeError):
    """Raised when EasyOCR or its language assets are unavailable."""


def preprocess_plate(image: np.ndarray) -> np.ndarray:
    """Prepare a cropped plate image for OCR using a sensible DIP pipeline."""
    if image is None or image.size == 0:
        raise ValueError("Plate image is empty")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    enlarged = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(enlarged)
    blurred = cv2.bilateralFilter(enhanced, 7, 25, 25)
    _, threshold = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((2, 2), dtype=np.uint8)
    return cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel)


def normalize_indian_plate(text: str) -> str:
    """Remove OCR punctuation and uppercase an Indian registration string."""
    normalized = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    return normalized


def validate_indian_plate(text: str) -> bool:
    """Perform basic format validation, not registration-database verification."""
    normalized = normalize_indian_plate(text)
    # Common modern format, for example MH12AB1234.
    return re.fullmatch(r"[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}", normalized) is not None


def recognize_plate_text(image: np.ndarray, languages: list[str] | None = None):
    """Run EasyOCR on a plate crop and return text/confidence pairs.

    EasyOCR may need to download language model assets on first use.
    This function raises OCRUnavailableError instead of pretending OCR worked.
    """
    if image is None or image.size == 0:
        raise ValueError("Plate image is empty")

    try:
        import easyocr
    except ImportError as exc:
        raise OCRUnavailableError("EasyOCR is not installed") from exc

    try:
        reader = easyocr.Reader(
            languages or ["en"],
            gpu=False,
            download_enabled=False,
        )
        prepared = preprocess_plate(image)
        ocr_results = reader.readtext(prepared, detail=1)
    except Exception as exc:
        raise OCRUnavailableError(
            f"EasyOCR could not initialize or recognize text: {exc}"
        ) from exc

    recognized = []
    for _, text, confidence in ocr_results:
        normalized = normalize_indian_plate(text)
        if normalized:
            recognized.append({
                "text": normalized,
                "confidence": float(confidence),
                "valid_format": validate_indian_plate(normalized),
            })
    return recognized
