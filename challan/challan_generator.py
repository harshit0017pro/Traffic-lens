"""Generate downloadable PDF records for simulated Traffic Lens challans."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def generate_challan_pdf(record: dict, output_path: str | Path) -> Path:
    """Create a clearly labelled academic/simulated challan PDF."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pdf = canvas.Canvas(str(path), pagesize=A4)
    width, height = A4

    pdf.setTitle("Traffic Lens - Simulated E-Challan")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawCentredString(width / 2, height - 60, "TRAFFIC LENS")
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawCentredString(width / 2, height - 85, "SIMULATED ACADEMIC E-CHALLAN")

    pdf.setFont("Helvetica", 11)
    lines = [
        f"Challan ID: {record['challan_id']}",
        f"Registration Number: {record['registration_number']}",
        f"Violation Type: {record['violation_type']}",
        f"Date and Time: {record['date_time']}",
        f"Demonstration Fine: INR {record['fine_amount']}",
        f"Manual Verification: {'Yes' if record.get('manual_verified') else 'No'}",
        f"Evidence Path: {record.get('evidence_image_path', 'Not provided')}",
    ]

    y = height - 140
    for line in lines:
        pdf.drawString(60, y, line)
        y -= 28

    pdf.setFillColorRGB(0.8, 0.2, 0.2)
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(60, y - 20, "This is not a legal government challan.")
    pdf.save()
    return path
