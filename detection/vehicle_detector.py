"""Vehicle detection using a configurable pretrained YOLO model."""

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


VEHICLE_CLASS_NAMES = {"car", "motorcycle", "bus", "truck"}


class ModelUnavailableError(RuntimeError):
    """Raised when a requested YOLO model cannot be loaded."""


def count_vehicle_classes(results: Iterable, allowed_names: set[str] | None = None) -> dict[str, int]:
    """Count supported vehicle classes in Ultralytics prediction results.

    This function is independent from Streamlit and accepts any iterable of
    Ultralytics result objects. It does not create fake detections.
    """
    names = allowed_names or VEHICLE_CLASS_NAMES
    counts = {name: 0 for name in ("car", "motorcycle", "bus", "truck")}

    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        class_ids = getattr(boxes, "cls", None)
        if class_ids is None:
            continue
        class_names = getattr(result, "names", {})
        for class_id in class_ids:
            class_index = int(class_id.item()) if hasattr(class_id, "item") else int(class_id)
            class_name = class_names.get(class_index, str(class_index))
            if class_name in names:
                counts[class_name] += 1
    return counts


def load_yolo_model(model_path: str | Path):
    """Load a YOLO model lazily. Missing packages/models get clear errors."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ModelUnavailableError("Ultralytics is not installed") from exc

    path = Path(model_path)
    if not path.exists():
        raise ModelUnavailableError(
            f"Model weight not found: {path}. Download a pretrained YOLO weight "
            "to this location only after understanding the download source."
        )
    try:
        return YOLO(str(path))
    except Exception as exc:
        raise ModelUnavailableError(f"Could not load YOLO model: {path}") from exc


def detect_vehicles(
    model,
    image: np.ndarray,
    confidence: float = 0.25,
    image_size: int = 640,
) -> tuple[np.ndarray, dict[str, int], list[dict]]:
    """Run vehicle detection on one image and return annotations and counts."""
    if image is None or image.size == 0:
        raise ValueError("Image is empty")

    results = model.predict(
        source=image,
        conf=confidence,
        imgsz=int(image_size),
        verbose=False,
    )
    counts = count_vehicle_classes(results)
    annotated = image.copy()

    detections = []
    if results:
        boxes = results[0].boxes
        names = results[0].names
        for box in boxes:
            class_id = int(box.cls.item())
            class_name = names.get(class_id, str(class_id))
            if class_name not in VEHICLE_CLASS_NAMES:
                continue
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            detections.append({
                "class_name": class_name,
                "confidence": float(box.conf.item()),
                "box": [int(x1), int(y1), int(x2), int(y2)],
            })
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
            cv2.putText(
                annotated,
                f"{class_name} {float(box.conf.item()):.2f}",
                (int(x1), max(16, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )
    return annotated, counts, detections


def process_video(model, video_path: str | Path, confidence: float = 0.25, frame_limit: int = 120):
    """Read a video and run detection on sampled frames.

    frame_limit prevents accidental processing of an entire very large video.
    The result is a list of annotated frames and class totals for processed frames.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    annotated_frames = []
    totals = {name: 0 for name in ("car", "motorcycle", "bus", "truck")}
    processed_frames = 0

    try:
        while processed_frames < frame_limit:
            success, frame = capture.read()
            if not success:
                break
            if processed_frames % 10 != 0:
                processed_frames += 1
                continue

            annotated, counts, _ = detect_vehicles(model, frame, confidence)
            for name in totals:
                totals[name] += counts[name]
            if len(annotated_frames) < 12:
                annotated_frames.append(annotated)
            processed_frames += 1
    finally:
        capture.release()

    return annotated_frames, totals, processed_frames
