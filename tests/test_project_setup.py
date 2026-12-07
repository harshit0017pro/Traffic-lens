from pathlib import Path


def test_project_directories_exist():
    project_root = Path(__file__).resolve().parents[1]

    required_directories = [
        "data", "models", "dip", "detection", "traffic_control",
        "challan", "database", "dashboard", "tests", "outputs",
    ]

    for directory_name in required_directories:
        assert (project_root / directory_name).is_dir()
