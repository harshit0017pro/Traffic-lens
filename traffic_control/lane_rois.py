"""Editable and persistent polygon ROIs for four simulated approaches."""

import json
from pathlib import Path

import cv2
import numpy as np


APPROACHES = ("North", "South", "East", "West")


def default_lane_rois(width: int, height: int) -> dict[str, list[list[int]]]:
    """Return editable quadrant polygons for an initial one-camera layout."""
    middle_x, middle_y = width // 2, height // 2
    return {
        "North": [[0, 0], [middle_x, 0], [middle_x, middle_y], [0, middle_y]],
        "East": [[middle_x, 0], [width - 1, 0], [width - 1, middle_y], [middle_x, middle_y]],
        "South": [[middle_x, middle_y], [width - 1, middle_y], [width - 1, height - 1], [middle_x, height - 1]],
        "West": [[0, middle_y], [middle_x, middle_y], [middle_x, height - 1], [0, height - 1]],
    }


def validate_lane_rois(rois: dict, width: int, height: int) -> None:
    """Raise ValueError unless all four polygons fit inside the video frame."""
    if set(rois) != set(APPROACHES):
        raise ValueError(f"ROI configuration must contain exactly: {', '.join(APPROACHES)}")
    for approach, points in rois.items():
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError(f"{approach} must have at least three polygon points")
        for point in points:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or not all(isinstance(value, (int, float)) for value in point)
            ):
                raise ValueError(f"{approach} points must be [x, y] coordinate pairs")
            x, y = point
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"{approach} has a point outside the {width}x{height} frame")


def load_lane_rois(path: str | Path, width: int, height: int) -> dict | None:
    """Load saved polygon ROIs, validating them against the current frame."""
    roi_path = Path(path)
    if not roi_path.exists():
        return None
    with roi_path.open("r", encoding="utf-8") as file:
        rois = json.load(file)
    validate_lane_rois(rois, width, height)
    return rois


def save_lane_rois(path: str | Path, rois: dict, width: int, height: int) -> None:
    """Validate and save polygons in readable JSON format."""
    validate_lane_rois(rois, width, height)
    roi_path = Path(path)
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    roi_path.write_text(json.dumps(rois, indent=2), encoding="utf-8")


def assign_detections_to_lanes(detections: list[dict], rois: dict) -> dict[str, dict[str, int]]:
    """Count boxes by bottom-centre point inside the first matching polygon."""
    counts = {
        approach: {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        for approach in APPROACHES
    }
    polygons = {
        approach: np.asarray(points, dtype=np.int32)
        for approach, points in rois.items()
    }

    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        bottom_center = ((x1 + x2) / 2.0, float(y2))
        for approach in APPROACHES:
            inside = cv2.pointPolygonTest(polygons[approach], bottom_center, False)
            if inside >= 0:
                counts[approach][detection["class_name"]] += 1
                break
    return counts


def draw_lane_rois(frame: np.ndarray, rois: dict) -> np.ndarray:
    """Draw labelled polygons on a copy of the input frame."""
    output = frame.copy()
    colors = {
        "North": (255, 100, 0),
        "South": (0, 180, 255),
        "East": (0, 220, 0),
        "West": (220, 0, 220),
    }
    for approach, points in rois.items():
        polygon = np.asarray(points, dtype=np.int32)
        color = colors.get(approach, (255, 255, 255))
        cv2.polylines(output, [polygon], True, color, 3)
        x, y = polygon[0]
        cv2.putText(output, approach, (int(x) + 4, max(20, int(y) + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return output
