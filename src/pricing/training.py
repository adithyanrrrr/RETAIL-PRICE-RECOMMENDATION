"""Train, tune, select, evaluate and save the models."""
import json
import platform
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import RANDOM_STATE
from .data import (CATEGORY, COMPETITORS, NUMERIC_FEATURES, TARGET, build_features,
                   build_qty_features, load_data, quality_summary, time_split)

GRIDS = {
    "Linear Regression": (LinearRegression, {}),
    "Random Forest": (RandomForestRegressor, {
        "n_estimators": [300], "min_samples_leaf": [1, 2, 4],
        "max_features": [0.5, 0.8, 1.0], "random_state": [RANDOM_STATE]}),
    "Gradient Boosting": (GradientBoostingRegressor, {
        "n_estimators": [100, 200, 400], "learning_rate": [0.03, 0.1],
        "max_depth": [2, 3], "random_state": [RANDOM_STATE]}),
}
# The quantity model also sees the price being considered.
QTY_FEATURES = [TARGET, *NUMERIC_FEATURES]


def metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    mae = float(mean_absolute_error(actual, predicted))
    return {
        "mae": mae,
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape": float(np.mean(np.abs(predicted - actual) / actual) * 100),
        "r2": float(r2_score(actual, predicted)),
        "mae_percent_of_mean": float(mae / actual.mean() * 100),
    }


def baselines(frame: pd.DataFrame) -> dict:
    return {
        "Baseline: previous price": metrics(frame[TARGET], frame["lag_price"]),
        "Baseline: average competitor": metrics(frame[TARGET], frame[COMPETITORS].mean(axis=1)),
    }


def tune(factory, grid: dict, x_train, y_train, x_val, y_val):
    """Fit every combination on training data; keep the lowest validation MAE."""
    best = None
    for values in product(*grid.values()):
        params = dict(zip(grid.keys(), values))
        model = factory(**params).fit(x_train, y_train)
        error = mean_absolute_error(y_val, model.predict(x_val))
        if best is None or error < best[0]:
            best = (error, model, params)
    return best[1], best[2]


def noise_test(model, features: pd.DataFrame, level: float = 0.05) -> dict:
    """Move one numeric input at a time by +/-5% and measure the price change."""
    base = model.predict(features)
    result = {}
    for column in NUMERIC_FEATURES:
        changes = []
        for factor in (1 - level, 1 + level):
            noisy = features.copy()
            noisy[column] = noisy[column] * factor
            changes.append(np.abs(model.predict(noisy) - base) / base * 100)
        stacked = np.concatenate(changes)
        result[column] = {"max_change_percent": float(stacked.max()),
                          "share_over_10_percent": float((stacked > 10).mean() * 100)}
    return result


def tree_spread(forest, features: pd.DataFrame):
    values = features.to_numpy()
    per_tree = np.stack([tree.predict(values) for tree in forest.estimators_])
    return np.percentile(per_tree, 10, axis=0), np.percentile(per_tree, 90, axis=0)


def confidence_check(price_model, forest, features, actual) -> dict:
    """Does a narrower range really mean a smaller error? Measured on validation."""
    from .rules import confidence_level, price_range
    price = price_model.predict(features)
    p10, p90 = tree_spread(forest, features)
    levels = np.array([confidence_level(v, *price_range(v, a, b))
                       for v, a, b in zip(price, p10, p90)])
    error = np.abs(price - np.asarray(actual)) / np.asarray(actual) * 100
    return {level: {"rows": int((levels == level).sum()),
                    "mape": float(error[levels == level].mean()) if (levels == level).any() else None}
            for level in ("High", "Medium", "Low")}


def targets(test: dict, baseline: dict, noise: dict) -> list[dict]:
    best_baseline = min(v["mae"] for v in baseline.values())
    improvement = (best_baseline - test["mae"]) / best_baseline * 100
    worst_noise = max(v["max_change_percent"] for v in noise.values())
    rows = [
        ("R2 at least 0.80", test["r2"], test["r2"] >= 0.80),
        ("MAE within 10% of mean price (percent)", test["mae_percent_of_mean"],
         test["mae_percent_of_mean"] <= 10),
        ("MAPE at most 10 (percent)", test["mape"], test["mape"] <= 10),
        ("MAE at least 15% below best baseline (percent)", improvement, improvement >= 15),
        ("5% input noise moves price at most 10% (worst, percent)", worst_noise, worst_noise <= 10),
    ]
    return [{"target": t, "value": float(v), "met": bool(m)} for t, v, m in rows]


def run_training(data_path: Path, model_path: Path, metrics_path: Path,
                 report_path: Path | None = None, evaluate_test: bool = True) -> dict:
    raw = pd.read_csv(data_path)
    df = load_data(data_path)
    train, val, test = time_split(df)
    categories = sorted(train[CATEGORY].unique())
    unseen = set(df[CATEGORY]) - set(categories)
    if unseen:
        raise ValueError(f"Categories missing from the training period: {sorted(unseen)}")

    x_train, x_val = (build_features(p, categories) for p in (train, val))
    y_train, y_val = train[TARGET], val[TARGET]

    fitted, validation, chosen_params = {}, baselines(val), {}
    for name, (factory, grid) in GRIDS.items():
        fitted[name], chosen_params[name] = tune(factory, grid, x_train, y_train, x_val, y_val)
        validation[name] = metrics(y_val, fitted[name].predict(x_val))
    best_name = min(fitted, key=lambda n: validation[n]["mae"])
    price_model, forest = fitted[best_name], fitted["Random Forest"]

    # Demand is a next-observation forecast, so use each product's previous
    # observed quantity and product identity. No current/future quantity is used.
    demand = df.sort_values(["product_id", "date"]).copy()
    demand["lag_qty"] = demand.groupby("product_id")["qty"].shift(1)
    demand = demand.dropna(subset=["lag_qty"]).sort_values(["date", "product_id"]).reset_index(drop=True)
    q_train, q_val, q_test = time_split(demand)
    product_ids = sorted(q_train["product_id"].unique())
    q_train_x = build_qty_features(q_train, categories, product_ids)
    q_val_x = build_qty_features(q_val, categories, product_ids)
    qty_model, qty_params = tune(ExtraTreesRegressor, {
        "n_estimators": [300], "min_samples_leaf": [3, 5, 8],
        "max_features": [0.8, 1.0], "random_state": [RANDOM_STATE],
        "n_jobs": [1]}, q_train_x, q_train["qty"], q_val_x, q_val["qty"])

    def qty_scores(actual, predicted):
        return {"mae": float(mean_absolute_error(actual, predicted)),
                "r2": float(r2_score(actual, predicted))}

    qty_report = {
        "model": "Extra Trees Regressor with product identity and previous observed quantity",
        "validation": qty_scores(q_val["qty"], qty_model.predict(q_val_x)),
        "validation_median_baseline": qty_scores(q_val["qty"], np.full(len(q_val), q_train["qty"].median())),
        "params": qty_params,
        "features": ["unit_price", *NUMERIC_FEATURES, "lag_qty", "product_category_name", "product_id"],
    }

    importance = permutation_importance(
        price_model, x_val, y_val, n_repeats=20, random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error")
    grouped = {}
    for column, value in zip(x_val.columns, importance.importances_mean):
        key = "category" if column.startswith("category_") else column
        grouped[key] = grouped.get(key, 0.0) + float(value)

    # Leakage checks: remove suspicious inputs and see how the score moves.
    ablation = {}
    for label, dropped in (("all inputs", []), ("without competitor prices", COMPETITORS),
                           ("without previous price", ["lag_price"])):
        columns = [c for c in x_train.columns if c not in dropped]
        probe = type(price_model)(**price_model.get_params()).fit(x_train[columns], y_train)
        ablation[label] = metrics(y_val, probe.predict(x_val[columns]))

    result = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "data": quality_summary(raw),
        "split": {name: {"rows": len(part), "from": str(part["date"].min().date()),
                         "to": str(part["date"].max().date())}
                  for name, part in (("train", train), ("validation", val), ("test", test))},
        "best_model": best_name,
        "params": chosen_params,
        "validation": validation,
        "ablation_validation": ablation,
        "confidence_check_validation": confidence_check(price_model, forest, x_val, y_val),
        "noise_validation": noise_test(price_model, x_val),
        "importance": dict(sorted(grouped.items(), key=lambda kv: -kv[1])),
        "demand_model": qty_report,
        "test": None,
    }

    if evaluate_test:
        x_test = build_features(test, categories)
        predicted = price_model.predict(x_test)
        scores = {**baselines(test), best_name: metrics(test[TARGET], predicted)}
        changed = ~np.isclose(test[TARGET], test["lag_price"], atol=0.01)
        subsets = {}
        for label, mask in (("price changed", changed), ("price unchanged", ~changed)):
            if mask.sum() > 1:
                subsets[label] = {
                    "rows": int(mask.sum()),
                    "model_mae": float(mean_absolute_error(test[TARGET][mask], predicted[mask])),
                    "previous_price_mae": float(mean_absolute_error(
                        test[TARGET][mask], test["lag_price"][mask]))}
        noise = noise_test(price_model, x_test)
        errors = (test[[CATEGORY, TARGET]].assign(error=np.abs(predicted - test[TARGET])))
        result["test"] = {
            "scores": scores,
            "subsets": subsets,
            "by_category": {k: {"rows": int(len(g)), "mae": float(g["error"].mean())}
                            for k, g in errors.groupby(CATEGORY)},
            "noise": noise,
            "targets": targets(scores[best_name], baselines(test), noise),
            "demand": qty_scores(q_test["qty"], qty_model.predict(
                build_qty_features(q_test, categories, product_ids))),
            "predictions": [{"actual": float(a), "predicted": float(p)}
                            for a, p in zip(test[TARGET], predicted)],
        }

    bundle = {
        "price_model": price_model, "price_model_name": best_name,
        "range_model": forest, "qty_model": qty_model,
        "categories": categories, "qty_features": QTY_FEATURES,
        "product_ids": product_ids, "qty_median": float(q_train["qty"].median()),
        "ranges": {c: (float(train[c].min()), float(train[c].max())) for c in NUMERIC_FEATURES},
        "versions": result["versions"], "trained_at": result["trained_at"],
    }
    for path in (model_path, metrics_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)
    Path(metrics_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    if report_path:
        from .report import write_report
        write_report(result, report_path)
    return result
