"""Paths and settings. Values can be overridden by environment variables or .env."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_env_file(path: Path) -> None:
    """Minimal KEY=VALUE reader; real environment variables take priority."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(ROOT / ".env")


def _path(name: str, default: str) -> Path:
    path = Path(os.environ.get(name) or default)
    return path if path.is_absolute() else ROOT / path


DATA_PATH = _path("PRICING_DATA_PATH", "data/raw/retail_price.csv")
MODEL_PATH = _path("PRICING_MODEL_PATH", "models/model.joblib")
METRICS_PATH = _path("PRICING_METRICS_PATH", "models/metrics.json")
DB_PATH = _path("PRICING_DB_PATH", "db/recommendations.db")
REPORT_PATH = ROOT / "reports" / "evaluation_report.md"
CURRENCY = os.environ.get("PRICING_CURRENCY_SYMBOL", "")
RANDOM_STATE = 42
