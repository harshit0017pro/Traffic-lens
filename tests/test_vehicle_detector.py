from types import SimpleNamespace

from detection.vehicle_detector import VEHICLE_CLASS_NAMES, count_vehicle_classes


class FakeTensor:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


def test_vehicle_class_names_include_required_categories():
    assert VEHICLE_CLASS_NAMES == {"car", "motorcycle", "bus", "truck"}


def test_count_vehicle_classes_counts_only_supported_vehicles():
    names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 0: "person"}
    boxes = SimpleNamespace(
        cls=[FakeTensor(2), FakeTensor(2), FakeTensor(3), FakeTensor(5), FakeTensor(7), FakeTensor(0)]
    )
    result = SimpleNamespace(boxes=boxes, names=names)

    counts = count_vehicle_classes([result])

    assert counts == {"car": 2, "motorcycle": 1, "bus": 1, "truck": 1}
