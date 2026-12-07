from challan.fine_calculator import calculate_fine, generate_challan_id, load_fine_rules
from challan.challan_generator import generate_challan_pdf
from database.db import get_challans, insert_challan


def test_load_fine_rules_contains_initial_violations():
    rules = load_fine_rules()
    assert "No helmet" in rules
    assert "Red-light jumping" in rules


def test_calculate_configured_fine():
    assert calculate_fine("No helmet") == 500
    assert calculate_fine("Red-light jumping") == 1000


def test_unknown_violation_returns_error():
    try:
        calculate_fine("Unknown violation")
        assert False, "Expected ValueError"
    except ValueError:
        assert True


def test_challan_id_is_unique_format():
    first = generate_challan_id()
    second = generate_challan_id()
    assert first.startswith("TL-")
    assert len(first) == 15
    assert first != second


def test_database_insert_and_retrieve(tmp_path):
    database_path = tmp_path / "trafficlens.db"
    record = {
        "challan_id": "TL-TEST123456",
        "registration_number": "MH12AB1234",
        "violation_type": "No helmet",
        "date_time": "2026-12-06 12:00:00",
        "fine_amount": 500,
        "evidence_image_path": "",
        "manual_verified": True,
    }
    insert_challan(database_path, record)
    rows = get_challans(database_path)
    assert len(rows) == 1
    assert rows[0]["registration_number"] == "MH12AB1234"


def test_pdf_generation(tmp_path):
    pdf_path = tmp_path / "challan.pdf"
    record = {
        "challan_id": "TL-TEST123456",
        "registration_number": "MH12AB1234",
        "violation_type": "No helmet",
        "date_time": "2026-12-06 12:00:00",
        "fine_amount": 500,
        "manual_verified": True,
    }
    result = generate_challan_pdf(record, pdf_path)
    assert result.exists()
    assert result.stat().st_size > 0
