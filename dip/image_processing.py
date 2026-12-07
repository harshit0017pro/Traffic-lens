"""Beginner-friendly Digital Image Processing utilities.

This module converts images to NumPy arrays and uses OpenCV functions.
It does not make predictions or claim that a result is a real violation.
"""

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk or raise a clear error if it cannot be read."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    return image


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode an uploaded image into an OpenCV BGR image."""
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Uploaded file is not a readable image")
    return image


def grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR or BGRA image to a single-channel grayscale image."""
    if len(image.shape) == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def gaussian_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply Gaussian blur. Kernel size must be an odd positive number."""
    kernel_size = max(1, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Remove small noise with a median filter."""
    kernel_size = max(1, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.medianBlur(image, kernel_size)


def clahe_enhancement(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Improve local contrast, especially useful for plate text and dark areas."""
    gray = grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=max(0.1, float(clip_limit)), tileGridSize=(8, 8))
    return clahe.apply(gray)


def clahe_color_enhancement(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE to luminance while keeping a color image for YOLO."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=max(0.1, float(clip_limit)),
        tileGridSize=(8, 8),
    )
    enhanced = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def preprocess_vehicle_image(image: np.ndarray) -> dict[str, np.ndarray]:
    """Return each stage of the optional CLAHE + Gaussian vehicle pipeline."""
    enhanced = clahe_color_enhancement(image)
    blurred = gaussian_blur(enhanced, 5)
    return {
        "Original": image.copy(),
        "CLAHE": enhanced,
        "Gaussian blur": blurred,
    }


def classify_signal_state(image: np.ndarray) -> tuple[str, dict[str, int], dict[str, np.ndarray]]:
    """Estimate a signal color in an already-marked crop using HSV masks.

    The largest mask-pixel count wins. An empty crop is UNKNOWN; this is a
    color heuristic and not a certified traffic-signal detector.
    """
    if image is None or image.size == 0:
        raise ValueError("Signal region is empty")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = {
        "RED": cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 80, 60]), np.array([10, 255, 255])),
            cv2.inRange(hsv, np.array([170, 80, 60]), np.array([179, 255, 255])),
        ),
        "YELLOW": cv2.inRange(hsv, np.array([15, 80, 80]), np.array([35, 255, 255])),
        "GREEN": cv2.inRange(hsv, np.array([36, 60, 50]), np.array([90, 255, 255])),
    }
    counts = {name: int(cv2.countNonZero(mask)) for name, mask in masks.items()}
    state = max(counts, key=counts.get) if max(counts.values(), default=0) else "UNKNOWN"
    return state, counts, masks


def preprocess_plate_steps(image: np.ndarray) -> dict[str, np.ndarray]:
    """Prepare a plate crop and expose zoom/grayscale/CLAHE/threshold/morph steps."""
    if image is None or image.size == 0:
        raise ValueError("Plate image is empty")
    zoomed = zoom_image(image, 2.0)
    gray = grayscale(zoomed)
    enhanced = clahe_enhancement(gray)
    thresholded = otsu_threshold(enhanced)
    cleaned = morphology(thresholded, "closing", 2)
    return {
        "Original crop": image.copy(),
        "Zoom": zoomed,
        "Grayscale": gray,
        "CLAHE": enhanced,
        "Otsu threshold": thresholded,
        "Morphological closing": cleaned,
    }


def sobel_edges(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Calculate magnitude of horizontal and vertical Sobel gradients."""
    gray = grayscale(image)
    kernel_size = 3 if int(kernel_size) <= 3 else 5
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=kernel_size)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=kernel_size)
    magnitude = cv2.magnitude(gx, gy)
    return cv2.convertScaleAbs(magnitude)


def canny_edges(image: np.ndarray, low_threshold: int = 100, high_threshold: int = 200) -> np.ndarray:
    """Detect strong and connected edges using Canny edge detection."""
    gray = grayscale(image)
    low_threshold = max(0, int(low_threshold))
    high_threshold = max(low_threshold, int(high_threshold))
    return cv2.Canny(gray, low_threshold, high_threshold)


def otsu_threshold(image: np.ndarray) -> np.ndarray:
    """Automatically find a threshold and convert to a binary image."""
    gray = grayscale(image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def adaptive_threshold(image: np.ndarray, block_size: int = 11, constant: int = 2) -> np.ndarray:
    """Apply a threshold that adapts to local lighting in the image."""
    gray = grayscale(image)
    block_size = max(3, int(block_size))
    if block_size % 2 == 0:
        block_size += 1
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, int(constant),
    )


def morphology(image: np.ndarray, operation: str = "opening", kernel_size: int = 3) -> np.ndarray:
    """Apply erosion, dilation, opening, or closing."""
    gray = grayscale(image)
    kernel_size = max(1, int(kernel_size))
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    operations = {
        "erosion": cv2.MORPH_ERODE,
        "dilation": cv2.MORPH_DILATE,
        "opening": cv2.MORPH_OPEN,
        "closing": cv2.MORPH_CLOSE,
    }
    operation_name = operation.lower()
    if operation_name not in operations:
        raise ValueError(f"Unknown morphology operation: {operation}")
    return cv2.morphologyEx(gray, operations[operation_name], kernel)


def find_contours(image: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Detect contours and draw them on a copy of the input image."""
    gray = grayscale(image)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output = image.copy()
    if len(output.shape) == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(output, contours, -1, (0, 255, 0), 2)
    return output, contours


def hsv_color_segmentation(
    image: np.ndarray,
    lower_hsv: Iterable[int],
    upper_hsv: Iterable[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Create a mask for a chosen HSV colour range and apply it to the image."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower = np.array(lower_hsv, dtype=np.uint8)
    upper = np.array(upper_hsv, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    segmented = cv2.bitwise_and(image, image, mask=mask)
    return mask, segmented


def perspective_transform(
    image: np.ndarray,
    source_points: Iterable[Iterable[float]],
    output_width: int,
    output_height: int,
) -> np.ndarray:
    """Transform a four-point quadrilateral into a rectangular top view."""
    source = np.array(source_points, dtype=np.float32)
    if source.shape != (4, 2):
        raise ValueError("Perspective transformation requires exactly four (x, y) points")

    destination = np.array([
        [0, 0],
        [output_width - 1, 0],
        [output_width - 1, output_height - 1],
        [0, output_height - 1],
    ], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(image, matrix, (output_width, output_height))


def zoom_image(image: np.ndarray, scale: float = 1.5) -> np.ndarray:
    """Zoom into the centre of an image while keeping the output size equal."""
    scale = max(1.0, float(scale))
    height, width = image.shape[:2]
    new_width = int(width * scale)
    new_height = int(height * scale)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    x_start = (new_width - width) // 2
    y_start = (new_height - height) // 2
    return resized[y_start:y_start + height, x_start:x_start + width]
