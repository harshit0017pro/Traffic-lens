"""SQLite storage for simulated Traffic Lens challans."""

import sqlite3
from pathlib import Path


CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS challans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    challan_id TEXT NOT NULL,
    registration_number TEXT NOT NULL,
    violation_type TEXT NOT NULL,
    date_time TEXT NOT NULL,
    fine_amount INTEGER NOT NULL,
    evidence_image_path TEXT,
    manual_verified INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'Simulated'
)
"""


def connect_database(database_path: str | Path):
    """Create the database folder if needed and return a SQLite connection."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute(CREATE_TABLE_SQL)
    connection.commit()
    return connection


def insert_challan(database_path: str | Path, record: dict) -> int:
    """Insert a challan record and return its numeric database ID."""
    with connect_database(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO challans
            (challan_id, registration_number, violation_type, date_time,
             fine_amount, evidence_image_path, manual_verified, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["challan_id"], record["registration_number"],
                record["violation_type"], record["date_time"],
                record["fine_amount"], record.get("evidence_image_path", ""),
                1 if record.get("manual_verified", False) else 0,
                record.get("status", "Simulated"),
            ),
        )
        return int(cursor.lastrowid)


def get_challans(database_path: str | Path) -> list[dict]:
    """Return all challans newest first as plain dictionaries."""
    with connect_database(database_path) as connection:
        rows = connection.execute(
            "SELECT * FROM challans ORDER BY id DESC"
        ).fetchall()
        return [dict(row) for row in rows]
