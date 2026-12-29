import pytest

from pricing.recommender import InvalidInput


def test_good_inputs_accepted(recommender, good_inputs):
    assert recommender.recommend(good_inputs)["input_status"] == "OK"


@pytest.mark.parametrize("name,value", [
    ("comp_1", 0), ("lag_price", -5), ("cost", 0), ("freight_price", -1),
    ("product_score", 6), ("month", 13), ("month", 2.5), ("holiday", -1),
    ("comp_2", float("nan")), ("comp_3", float("inf")), ("comp_3", None),
    ("comp_3", "80"), ("category", "spaceships")])
def test_impossible_values_rejected(recommender, good_inputs, name, value):
    with pytest.raises(InvalidInput):
        recommender.recommend({**good_inputs, name: value})


def test_out_of_range_is_flagged_and_rechecked(recommender, good_inputs):
    result = recommender.recommend({**good_inputs, "lag_price": 5000.0})
    assert result["input_status"] == "OUT_OF_RANGE"
    assert result["decision"] == "Recheck"
    assert result["warnings"]
