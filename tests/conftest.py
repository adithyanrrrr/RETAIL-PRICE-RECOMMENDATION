import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing.recommender import Recommender      # noqa: E402
from pricing.training import run_training        # noqa: E402

DATA = ROOT / "data" / "raw" / "retail_price.csv"


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Train on the real dataset into a temporary folder (test set left unused)."""
    folder = tmp_path_factory.mktemp("models")
    result = run_training(DATA, folder / "model.joblib", folder / "metrics.json",
                          evaluate_test=False)
    return result, folder


@pytest.fixture(scope="session")
def recommender(trained):
    return Recommender.load(trained[1] / "model.joblib")


@pytest.fixture
def good_inputs():
    return {"category": "garden_tools", "comp_1": 80.0, "comp_2": 90.0, "comp_3": 85.0,
            "lag_price": 82.0, "freight_price": 18.0, "product_score": 4.2,
            "weekend": 9, "holiday": 1, "month": 3, "cost": 55.0}
