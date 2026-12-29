"""Load the saved models once and turn user inputs into a recommendation."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import rules
from .data import CATEGORY, COMPETITORS, TARGET, build_features, build_qty_features
from .training import tree_spread
from .validation import ValidationResult, validate


class InvalidInput(ValueError):
    def __init__(self, result: ValidationResult):
        super().__init__("; ".join(result.errors))
        self.result = result


class Recommender:
    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.categories = bundle["categories"]
        self.ranges = bundle["ranges"]

    @classmethod
    def load(cls, path: Path) -> "Recommender":
        # joblib files can run code when loaded: only load files you trained yourself.
        if not Path(path).exists():
            raise FileNotFoundError("No trained model found. Run: python scripts/train.py")
        bundle = joblib.load(path)
        trained_with = bundle["versions"]["scikit_learn"]
        if trained_with != sklearn.__version__:
            raise RuntimeError(
                f"Model was trained with scikit-learn {trained_with}, but {sklearn.__version__} "
                "is installed. Run: python scripts/train.py")
        return cls(bundle)

    def _frame(self, rows: list[dict]) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        frame[CATEGORY] = frame["category"]
        return frame

    def predict_prices(self, rows: list[dict]) -> np.ndarray:
        features = build_features(self._frame(rows), self.categories)
        return self.bundle["price_model"].predict(features)

    def recommend(self, inputs: dict) -> dict:
        check = validate(inputs, self.ranges, self.categories)
        if not check.ok:
            raise InvalidInput(check)

        features = build_features(self._frame([inputs]), self.categories)
        price = float(self.bundle["price_model"].predict(features)[0])
        p10, p90 = tree_spread(self.bundle["range_model"], features)
        low, high = rules.price_range(price, float(p10[0]), float(p90[0]))

        qty_inputs = {**inputs, TARGET: price,
                      "product_id": inputs.get("product_id", self.bundle["product_ids"][0]),
                      "lag_qty": inputs.get("lag_qty", self.bundle["qty_median"])}
        qty_frame = self._frame([qty_inputs])
        quantity_features = build_qty_features(
            qty_frame, self.categories, self.bundle["product_ids"])
        quantity = max(float(self.bundle["qty_model"].predict(quantity_features)[0]), 0.0)

        average = sum(inputs[c] for c in COMPETITORS) / len(COMPETITORS)
        margin = rules.margin(price, inputs["cost"])
        confidence = rules.confidence_level(price, low, high)
        return {
            "recommended_price": price, "range_low": low, "range_high": high,
            "confidence_level": confidence,
            "strategy": rules.strategy_label(price, average),
            "average_competitor": average,
            "predicted_qty": quantity,
            "profit": (price - inputs["cost"]) * quantity,
            "margin": margin,
            "decision": rules.final_decision(confidence, margin, bool(check.warnings)),
            "input_status": "OUT_OF_RANGE" if check.warnings else "OK",
            "warnings": check.warnings,
        }

    def what_if(self, inputs: dict, spread: float = 0.30, steps: int = 25) -> pd.DataFrame:
        """Scale all three competitor prices together and re-run the price model."""
        factors = np.linspace(1 - spread, 1 + spread, steps)
        rows = [{**inputs, **{c: inputs[c] * f for c in COMPETITORS}} for f in factors]
        average = [sum(r[c] for c in COMPETITORS) / len(COMPETITORS) for r in rows]
        low, high = zip(*(self.ranges[c] for c in COMPETITORS))
        in_range = [all(lo <= r[c] <= hi for c, lo, hi in zip(COMPETITORS, low, high)) for r in rows]
        return pd.DataFrame({
            "change_percent": (factors - 1) * 100,
            "average_competitor": average,
            "recommended_price": self.predict_prices(rows),
            "within_training_range": in_range,
        })
