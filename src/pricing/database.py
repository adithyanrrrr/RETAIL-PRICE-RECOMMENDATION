"""SQLite history. All values are passed as query parameters."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import ROOT

COLUMNS = [
    "created_at", "category", "comp_1", "comp_2", "comp_3", "lag_price", "freight_price",
    "product_score", "weekend", "holiday", "month", "cost", "recommended_price", "range_low",
    "range_high", "predicted_qty", "profit", "margin", "confidence_level", "strategy",
    "decision", "input_status",
]


class HistoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            with connection:      # commits on success, rolls back on error
                yield connection
        finally:
            connection.close()

    def save(self, inputs: dict, result: dict) -> int:
        record = {**inputs, **result, "created_at": datetime.now().isoformat(" ", "seconds")}
        placeholders = ", ".join("?" for _ in COLUMNS)
        with self._connect() as db:
            cursor = db.execute(
                f"INSERT INTO recommendations ({', '.join(COLUMNS)}) VALUES ({placeholders})",
                [record[c] for c in COLUMNS])
            return cursor.lastrowid

    def all(self) -> pd.DataFrame:
        with self._connect() as db:
            return pd.read_sql_query(
                "SELECT * FROM recommendations ORDER BY recommendation_id DESC", db)

    def delete(self, recommendation_id: int) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM recommendations WHERE recommendation_id = ?",
                              (int(recommendation_id),)).rowcount > 0

    def clear(self) -> int:
        with self._connect() as db:
            return db.execute("DELETE FROM recommendations").rowcount
