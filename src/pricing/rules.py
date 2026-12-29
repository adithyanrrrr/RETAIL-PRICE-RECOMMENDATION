"""The rules of synopsis Section 7. Pure functions, covered by unit tests."""

HIGH_CONFIDENCE_BELOW = 0.10   # range width / price
LOW_CONFIDENCE_ABOVE = 0.20
STRATEGY_BAND = 0.05           # gap to average competitor price
APPROVE_MARGIN = 0.10
_EPS = 1e-9                    # so exact boundaries are not lost to float error


def price_range(price: float, p10: float, p90: float) -> tuple[float, float]:
    """Centre the 10th-90th percentile spread of the trees on the recommended price."""
    half = max(p90 - p10, 0.0) / 2
    return max(price - half, 0.0), price + half


def confidence_level(price: float, low: float, high: float) -> str:
    ratio = (high - low) / price
    if ratio < HIGH_CONFIDENCE_BELOW - _EPS:
        return "High"
    if ratio <= LOW_CONFIDENCE_ABOVE + _EPS:
        return "Medium"
    return "Low"


def strategy_label(price: float, average_competitor: float) -> str:
    gap = (price - average_competitor) / average_competitor
    if gap > STRATEGY_BAND + _EPS:
        return "Premium"
    if gap < -STRATEGY_BAND - _EPS:
        return "Competitive"
    return "Balanced"


def margin(price: float, cost: float) -> float:
    return (price - cost) / price


def final_decision(confidence: str, margin_value: float, out_of_range: bool) -> str:
    """Recheck is tested first, then Approve; everything else is Review."""
    if out_of_range or confidence == "Low" or margin_value < -_EPS:
        return "Recheck"
    if confidence == "High" and margin_value >= APPROVE_MARGIN - _EPS:
        return "Approve"
    return "Review"
