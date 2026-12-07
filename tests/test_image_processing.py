import numpy as np

from dip.image_processing import (
    adaptive_threshold,
    canny_edges,
    classify_signal_state,
    clahe_color_enhancement,
    clahe_enhancement,
    gaussian_blur,
    grayscale,
    median_filter,
    morphology,
    otsu_threshold,
    preprocess_plate_steps,
    preprocess_vehicle_image,
    sobel_edges,
    zoom_image,
)


def make_test_image():
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    cv2_rectangle = (20, 20, 60, 60)
    x1, y1, x2, y2 = cv2_rectangle
    image[y1:y2, x1:x2] = 200
    return image


def test_grayscale_returns_one_channel():
    result = grayscale(make_test_image())
    assert result.shape == (80, 80)
    assert result.dtype == np.uint8


def test_gaussian_and_median_blur_keep_image_shape():
    image = make_test_image()
    assert gaussian_blur(image, 5).shape == image.shape
    assert median_filter(image, 5).shape == image.shape


def test_clahe_and_sobel_keep_working():
    image = make_test_image()
    assert clahe_enhancement(image).shape == (80, 80)
    assert sobel_edges(image).shape == (80, 80)


def test_canny_and_threshold_outputs_are_binary():
    image = make_test_image()
    for result in (canny_edges(image), otsu_threshold(image), adaptive_threshold(image)):
        assert result.shape == (80, 80)
        assert set(np.unique(result)).issubset({0, 255})


def test_morphology_operations_keep_shape():
    image = make_test_image()
    for operation in ("erosion", "dilation", "opening", "closing"):
        assert morphology(image, operation, 3).shape == (80, 80)


def test_zoom_returns_original_dimensions():
    image = make_test_image()
    result = zoom_image(image, 2.0)
    assert result.shape == image.shape


def test_vehicle_preprocessing_keeps_color_and_exposes_stages():
    image = make_test_image()
    assert clahe_color_enhancement(image).shape == image.shape
    stages = preprocess_vehicle_image(image)
    assert list(stages) == ["Original", "CLAHE", "Gaussian blur"]
    assert stages["Gaussian blur"].shape == (80, 80, 3)


def test_signal_color_segmentation_detects_synthetic_red_crop():
    red_image = np.zeros((20, 20, 3), dtype=np.uint8)
    red_image[:, :] = (0, 0, 255)
    state, counts, masks = classify_signal_state(red_image)
    assert state == "RED"
    assert counts["RED"] == 400
    assert masks["RED"].shape == (20, 20)


def test_plate_pipeline_exposes_requested_preprocessing_steps():
    stages = preprocess_plate_steps(make_test_image())
    assert list(stages) == [
        "Original crop",
        "Zoom",
        "Grayscale",
        "CLAHE",
        "Otsu threshold",
        "Morphological closing",
    ]
