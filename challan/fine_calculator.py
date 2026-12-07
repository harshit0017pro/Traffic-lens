"""Configurable demonstration fine calculator."""

import json
from pathlib import Path


DEFAULT_FINE_RULES_PATH = Path(__file__).resolve().parents[1] / "fine_rules.json"


def load_fine_rules(path: str | Path = DEFAULT_FINE_RULES_PATH) -> dict:
    """Load demonstration fine amounts from JSON."""
    rules_path = Path(path)
    if not rules_path.exists():
        raise FileNotFoundError(f"Fine rules file not found: {rules_path}")
    with rules_path.open("r", encoding="utf-8") as rules_file:
        return json.load(rules_file)


def calculate_fine(violation_type: str, rules_path: str | Path = DEFAULT_FINE_RULES_PATH) -> int:
    """Return the configured simulated fine amount for a violation."""
    rules = load_fine_rules(rules_path)
    try:
        return int(rules[violation_type])
    except KeyError as exc:
        raise ValueError(f"Unknown violation type: {violation_type}") from exc


def generate_challan_id() -> str:
    """Generate a unique academic challan identifier."""
    import uuid
    return f"TL-{uuid.uuid4().hex[:12].upper()}"
