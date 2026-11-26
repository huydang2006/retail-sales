"""Global recursive LightGBM forecasting with known-future covariates."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.data_prep import load_processed_panel, save_forecasts, split_origin_window
from src.experiment_config import (
    HORIZONS,
    LGBM_LAG_DAYS,
    LGBM_PARAMETERS,
    LGBM_ROLLING_WINDOWS,
    ROLLING_ORIGINS,
)


SERIES_KEYS = ["store_nbr", "family"]
CATEGORICAL_FEATURES = ["store_nbr", "family", "day_of_week", "month"]
CALENDAR_FEATURES = [
    "day_of_week",
    "day_of_month",
    "month",
    "day_of_year",
    "is_weekend",
    "is_holiday",
    "onpromotion",
]
LAG_FEATURES = [f"lag_{days}" for days in LGBM_LAG_DAYS]
ROLLING_FEATURES = [f"rolling_mean_{days}" for days in LGBM_ROLLING_WINDOWS]
FEATURE_COLUMNS = [
    *SERIES_KEYS,
    *CALENDAR_FEATURES,
    *LAG_FEATURES,
    *ROLLING_FEATURES,
]


def build_training_features(training: pd.DataFrame) -> pd.DataFrame:
    """Create one-step features without using the target day's sales."""
    frame = training.sort_values(["date", *SERIES_KEYS]).copy()
    grouped_sales = frame.groupby(SERIES_KEYS, sort=False, observed=True)["sales"]

    for lag in LGBM_LAG_DAYS:
        frame[f"lag_{lag}"] = grouped_sales.shift(lag)
    for window in LGBM_ROLLING_WINDOWS:
        frame[f"rolling_mean_{window}"] = grouped_sales.transform(
            lambda values: values.shift(1).rolling(window, min_periods=window).mean()
        )

    return frame


def _categorical_categories(panel: pd.DataFrame) -> dict[str, list[object]]:
    return {
        column: list(panel[column].dropna().unique())
        for column in CATEGORICAL_FEATURES
    }


def _set_categories(
    frame: pd.DataFrame, categories: dict[str, list[object]]
) -> pd.DataFrame:
    result = frame.copy()
    for column, values in categories.items():
        result[column] = pd.Categorical(result[column], categories=values)
    return result


def _fit_global_model(
    training: pd.DataFrame,
    categories: dict[str, list[object]],
) -> LGBMRegressor:
    features = build_training_features(training).dropna(subset=FEATURE_COLUMNS)
    if features.empty:
        raise ValueError("not enough training history to build LightGBM lag features")
    features = _set_categories(features, categories)
    model = LGBMRegressor(
        **LGBM_PARAMETERS,
        n_jobs=-1,
        deterministic=True,
        force_col_wise=True,
    )
    model.fit(features[FEATURE_COLUMNS], features["sales"])
    return model


def _future_feature_rows(
    future: pd.DataFrame,
    histories: dict[tuple[object, object], list[float]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row in future.itertuples(index=False):
        key = (row.store_nbr, row.family)
        history = histories[key]
        if len(history) < max(max(LGBM_LAG_DAYS), max(LGBM_ROLLING_WINDOWS)):
            raise ValueError(f"insufficient history for LightGBM series {key!r}")

        values: dict[str, object] = {
            "store_nbr": row.store_nbr,
            "family": row.family,
            **{name: getattr(row, name) for name in CALENDAR_FEATURES},
        }
        values.update(
            {f"lag_{lag}": history[-lag] for lag in LGBM_LAG_DAYS}
        )
        values.update(
            {
                f"rolling_mean_{window}": float(np.mean(history[-window:]))
                for window in LGBM_ROLLING_WINDOWS
            }
        )
        rows.append(values)
    return pd.DataFrame.from_records(rows, columns=FEATURE_COLUMNS)


def _forecast_origin(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    panel: pd.DataFrame,
    origin: pd.Timestamp,
) -> list[dict[str, object]]:
    categories = _categorical_categories(panel)
    model = _fit_global_model(training, categories)
    histories = {
        key: group.sort_values("date")["sales"].astype(float).tolist()
        for key, group in training.groupby(SERIES_KEYS, sort=False, observed=True)
    }
    forecasts: list[dict[str, object]] = []
    horizon = max(HORIZONS)

    for day, future in validation.groupby("date", sort=True, observed=True):
        if len(future) != len(histories):
            raise ValueError(f"LightGBM future covariates are incomplete for {day.date()}")
        features = _future_feature_rows(future, histories)
        features = _set_categories(features, categories)
        predictions = np.asarray(model.predict(features[FEATURE_COLUMNS]), dtype=float)
        if predictions.shape != (len(future),) or not np.isfinite(predictions).all():
            raise ValueError(f"LightGBM returned invalid predictions for {day.date()}")
        predictions = np.maximum(predictions, 0.0)

        for row, prediction in zip(future.itertuples(index=False), predictions):
            key = (row.store_nbr, row.family)
            histories[key].append(float(prediction))
            forecasts.append(
                {
                    "origin": origin,
                    "date": day,
                    "store_nbr": row.store_nbr,
                    "family": row.family,
                    "forecast": float(prediction),
                }
            )

    if len(forecasts) != len(histories) * horizon:
        raise ValueError("LightGBM forecast did not cover the full 28-day horizon")
    return forecasts


def forecast_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Train one global model per origin and recursively forecast 28 days."""
    records: list[dict[str, object]] = []
    for origin in ROLLING_ORIGINS:
        training, validation = split_origin_window(panel, origin)
        records.extend(
            _forecast_origin(
                training,
                validation,
                panel,
                pd.Timestamp(origin),
            )
        )
    return pd.DataFrame.from_records(records)


def main() -> None:
    """Run LightGBM forecasts and save the aligned forecast table."""
    panel = load_processed_panel()
    forecasts = forecast_panel(panel)
    path = save_forecasts(forecasts, "lightgbm", panel)
    print(f"Saved LightGBM forecasts for {len(ROLLING_ORIGINS)} origins to {path}")


if __name__ == "__main__":
    main()
