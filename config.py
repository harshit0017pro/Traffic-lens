"""Project paths and configurable traffic simulation settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATABASE_PATH = PROJECT_ROOT / "database" / "trafficlens.db"
VEHICLE_MODEL_PATH = MODELS_DIR / "yolov8n.pt"
VEHICLE_CONFIDENCE = 0.25
YOLO_IMAGE_SIZE = 640
ANALYZE_EVERY_NTH_FRAME = 10
MAX_VIDEO_FRAMES = 1200
PLATE_MODEL_PATH = MODELS_DIR / "number_plate.pt"
LANE_ROI_CONFIG_PATH = PROJECT_ROOT / "lane_rois.json"

# Prototype vehicle-demand weights, not official PCU values.
VEHICLE_WEIGHTS = {
    "car": 1.0,
    "motorcycle": 1.5,
    "bus": 2.0,
    "truck": 2.0,
}

# Each video cycle uses a fixed plan; observations update only the next cycle.
CYCLE_LENGTH_MIN_SECONDS = 90
CYCLE_LENGTH_MAX_SECONDS = 180
CYCLE_LENGTH_SECONDS = 120
MIN_GREEN_SECONDS = 10
MAX_GREEN_SECONDS = 60
YELLOW_SECONDS = 3
ALL_RED_SECONDS = 2
MAX_GREEN_CHANGE_SECONDS = 10

# No simultaneous compatible movements unless explicitly enabled and listed.
OPPOSING_COMPATIBILITY_ENABLED = False
COMPATIBLE_MOVEMENT_GROUPS: list[set[str]] = []
