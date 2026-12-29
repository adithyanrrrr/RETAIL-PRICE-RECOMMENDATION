"""Input checks: impossible values are rejected, unfamiliar values are flagged."""
import math
from dataclasses import dataclass, field

LABELS = {
    "comp_1": "Competitor 1 price", "comp_2": "Competitor 2 price",
    "comp_3": "Competitor 3 price", "lag_price": "Previous price",
    "freight_price": "Freight price", "product_score": "Product score",
    "weekend": "Weekend days in month", "holiday": "Holidays in month",
    "month": "Month", "cost": "Product cost",
}
MUST_BE_POSITIVE = ["comp_1", "comp_2", "comp_3", "lag_price", "product_score", "cost"]
WHOLE_NUMBERS = {"weekend": (0, 10), "holiday": (0, 31), "month": (1, 12)}


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate(inputs: dict, ranges: dict, categories: list[str]) -> ValidationResult:
    result = ValidationResult()
    if inputs.get("category") not in categories:
        result.errors.append("Choose a product category from the list.")

    for name, label in LABELS.items():
        value = inputs.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            result.errors.append(f"{label} is required and must be a number.")
            continue
        if name in MUST_BE_POSITIVE and value <= 0:
            result.errors.append(f"{label} must be greater than zero.")
        elif name == "freight_price" and value < 0:
            result.errors.append(f"{label} cannot be negative.")
        elif name == "product_score" and value > 5:
            result.errors.append(f"{label} cannot be above 5.")
        elif name in WHOLE_NUMBERS:
            low, high = WHOLE_NUMBERS[name]
            if value != int(value) or not low <= value <= high:
                result.errors.append(f"{label} must be a whole number from {low} to {high}.")
        if name in ranges:
            low, high = ranges[name]
            if not low <= value <= high:
                result.warnings.append(
                    f"{label} ({value:g}) is outside the training range {low:g} to {high:g}.")
    return result
