import numpy as np

from detection.plate_recognizer import (
    normalize_indian_plate,
    preprocess_plate,
    validate_indian_plate,
)


def test_normalize_indian_plate_removes_spaces_and_punctuation():
    assert normalize_indian_plate(" mh-12 ab 1234 ") == "MH12AB1234"


def test_validate_common_indian_plate_format():
    assert validate_indian_plate("MH12AB1234")
    assert not validate_indian_plate("ABC123")


def test_preprocess_plate_returns_binary_single_channel_image():
    plate = np.full((40, 120, 3), 180, dtype=np.uint8)
    result = preprocess_plate(plate)
    assert len(result.shape) == 2
    assert result.shape == (80, 240)
    assert set(np.unique(result)).issubset({0, 255})
