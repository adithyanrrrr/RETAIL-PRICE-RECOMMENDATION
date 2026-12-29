import hashlib

import numpy as np
import pandas as pd
import pytest

from conftest import DATA
from pricing.data import (NUMERIC_FEATURES, build_features, clean, load_data, time_split)
from pricing.recommender import Recommender


def test_split_is_ordered_and_complete():
    df = load_data(DATA)
    train, val, test = time_split(df)
    assert train.date.max() < val.date.min() and val.date.max() < test.date.min()
    assert len(train) + len(val) + len(test) == len(df) == 676


def test_no_leaking_columns_used():
    assert not {"unit_price", "total_price", "qty"} & set(NUMERIC_FEATURES)


def test_features_have_fixed_columns_for_any_row():
    df = load_data(DATA)
    categories = sorted(df.product_category_name.unique())
    assert list(build_features(df.head(1), categories).columns) == \
        list(build_features(df.tail(7), categories).columns)


def test_missing_column_is_reported():
    with pytest.raises(ValueError, match="lag_price"):
        clean(pd.read_csv(DATA).drop(columns="lag_price"))


def test_training_does_not_modify_the_dataset(trained):
    before = hashlib.sha256(DATA.read_bytes()).hexdigest()
    expected = (DATA.parents[1] / "SHA256SUMS").read_text().split()[0]
    assert before == expected


def test_saved_model_reproduces_validation_score(trained, recommender):
    result, folder = trained
    _, val, _ = time_split(load_data(DATA))
    rows = val.rename(columns={"product_category_name": "category"}).to_dict("records")
    error = np.mean(np.abs(recommender.predict_prices(rows) - val.unit_price))
    assert error == pytest.approx(result["validation"][result["best_model"]]["mae"])


def test_what_if_matches_single_prediction(recommender, good_inputs):
    table = recommender.what_if(good_inputs, steps=5)
    assert table.recommended_price.iloc[2] == pytest.approx(
        recommender.recommend(good_inputs)["recommended_price"])


def test_missing_model_gives_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        Recommender.load(tmp_path / "none.joblib")
