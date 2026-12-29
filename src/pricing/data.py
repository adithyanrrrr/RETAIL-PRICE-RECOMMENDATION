"""Loading, cleaning, feature building and time-ordered splitting."""
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "unit_price"
COMPETITORS = ["comp_1", "comp_2", "comp_3"]
NUMERIC_FEATURES = [
    "comp_1", "comp_2", "comp_3", "lag_price", "freight_price",
    "product_score", "weekend", "holiday", "month",
]
CATEGORY = "product_category_name"
REQUIRED_COLUMNS = ["product_id", CATEGORY, "month_year", "qty", TARGET, *NUMERIC_FEATURES]
POSITIVE_COLUMNS = ["qty", TARGET, "lag_price", "product_score", *COMPETITORS]


def load_data(path: Path) -> pd.DataFrame:
    """Read the raw CSV (never modified on disk) and return a cleaned, sorted copy."""
    return clean(pd.read_csv(path))


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    df = raw.drop_duplicates().copy()
    df["date"] = pd.to_datetime(df["month_year"], format="%d-%m-%Y")
    df[CATEGORY] = df[CATEGORY].str.strip().str.lower()
    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df[(df[POSITIVE_COLUMNS] > 0).all(axis=1) & (df["freight_price"] >= 0)]
    if df.duplicated(["product_id", "date"]).any():
        raise ValueError("More than one row for the same product and month.")
    return df.sort_values(["date", "product_id"]).reset_index(drop=True)


def time_split(df: pd.DataFrame, train: float = 0.6, validation: float = 0.2):
    """Split by time. Boundaries fall between months so no month is shared."""
    ordered = df.sort_values(["date", "product_id"]).reset_index(drop=True)
    n = len(ordered)
    first_val = ordered["date"].iloc[int(n * train)]
    first_test = ordered["date"].iloc[int(n * (train + validation))]
    parts = (
        ordered[ordered["date"] < first_val],
        ordered[(ordered["date"] >= first_val) & (ordered["date"] < first_test)],
        ordered[ordered["date"] >= first_test],
    )
    if any(part.empty for part in parts):
        raise ValueError("Not enough months to make train, validation and test sets.")
    return parts


def build_features(frame: pd.DataFrame, categories: list[str],
                   numeric: list[str] = NUMERIC_FEATURES) -> pd.DataFrame:
    """Numeric inputs plus one-hot category columns, in a fixed order.

    Training and prediction both call this function, so they cannot drift apart.
    """
    features = frame[numeric].astype(float).copy()
    for name in categories:
        features[f"category_{name}"] = np.where(frame[CATEGORY] == name, 1.0, 0.0)
    return features


def quality_summary(raw: pd.DataFrame) -> dict:
    """Facts about the raw file, used in the report and the data explorer."""
    qty = raw["qty"]
    high = qty.quantile(0.75) + 1.5 * (qty.quantile(0.75) - qty.quantile(0.25))
    return {
        "rows": int(len(raw)),
        "columns": int(raw.shape[1]),
        "products": int(raw["product_id"].nunique()),
        "categories": int(raw[CATEGORY].nunique()),
        "missing_values": int(raw.isna().sum().sum()),
        "duplicate_rows": int(raw.duplicated().sum()),
        "qty_outliers_iqr": int((qty > high).sum()),
        "unchanged_price_share": float(np.isclose(raw[TARGET], raw["lag_price"], atol=0.01).mean()),
        "competitor_equals_price_share": {
            c: float(np.isclose(raw[c], raw[TARGET]).mean()) for c in COMPETITORS
        },
    }


def build_qty_features(frame: pd.DataFrame, categories: list[str],
                       product_ids: list[str]) -> pd.DataFrame:
    """Features for next-period demand; lag_qty must come from prior observations."""
    numeric = [TARGET, *NUMERIC_FEATURES, "lag_qty"]
    features = frame[numeric].astype(float).copy()
    for name in categories:
        features[f"category_{name}"] = np.where(frame[CATEGORY] == name, 1.0, 0.0)
    for product_id in product_ids:
        features[f"product_{product_id}"] = np.where(frame["product_id"] == product_id, 1.0, 0.0)
    return features
