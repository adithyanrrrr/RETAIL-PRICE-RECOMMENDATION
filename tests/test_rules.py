import pytest

from pricing import rules


@pytest.mark.parametrize("width,level", [(9.99, "High"), (10, "Medium"), (20, "Medium"),
                                         (20.01, "Low")])
def test_confidence_boundaries(width, level):
    assert rules.confidence_level(100, 100 - width / 2, 100 + width / 2) == level


@pytest.mark.parametrize("price,label", [(105.01, "Premium"), (105, "Balanced"),
                                         (95, "Balanced"), (94.99, "Competitive")])
def test_strategy_boundaries(price, label):
    assert rules.strategy_label(price, 100) == label


@pytest.mark.parametrize("confidence,margin,outside,decision", [
    ("High", 0.10, False, "Approve"), ("High", 0.099, False, "Review"),
    ("Medium", 0.50, False, "Review"), ("High", 0.0, False, "Review"),
    ("High", -0.01, False, "Recheck"), ("Low", 0.50, False, "Recheck"),
    ("High", 0.50, True, "Recheck")])
def test_decision_rules(confidence, margin, outside, decision):
    assert rules.final_decision(confidence, margin, outside) == decision


def test_range_is_centred_with_width_equal_to_spread():
    assert rules.price_range(100, 90, 110) == (90, 110)
    assert rules.price_range(100, 104, 114) == (95, 105)


def test_margin():
    assert rules.margin(100, 80) == pytest.approx(0.2)
