"""Evaluate saved rolling-origin forecasts and write reproducible metric tables."""

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.config import HORIZONS, STRUCTURAL_CLOSURE_DATES
from src.data_prep import (
    FORECAST_KEYS,
    FORECASTS_DIR,
    SERIES_KEYS,
    load_processed_panel,
    validate_forecasts,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
MODEL_FILES = {
    "ARIMA": FORECASTS_DIR / "arima_forecasts.csv",
    "LightGBM": FORECASTS_DIR / "lightgbm_forecasts.csv",
    "Chronos": FORECASTS_DIR / "chronos_forecasts.csv",
}


def score_series(
    actual: ArrayLike,
    forecast: ArrayLike,
    training: ArrayLike,
) -> dict[str, float]:
    """Calculate one series' MAE, RMSE and one-step-naive MASE."""
    actual_values = np.asarray(actual, dtype=float)
    forecast_values = np.asarray(forecast, dtype=float)
    training_values = np.asarray(training, dtype=float)

    if actual_values.ndim != 1 or forecast_values.ndim != 1 or training_values.ndim != 1:
        raise ValueError("actual, forecast and training must be one-dimensional")
    if actual_values.size == 0 or actual_values.shape != forecast_values.shape:
        raise ValueError("actual and forecast must have the same nonzero length")
    if training_values.size < 2:
        raise ValueError("training must contain at least two observations")
    if not (
        np.isfinite(actual_values).all()
        and np.isfinite(forecast_values).all()
        and np.isfinite(training_values).all()
    ):
        raise ValueError("metric inputs must contain only finite values")

    errors = actual_values - forecast_values
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    scale = float(np.mean(np.abs(np.diff(training_values))))
    mase = float("nan") if scale == 0 else mae / scale
    return {"mae": mae, "rmse": rmse, "mase": mase}


def aggregate_series_scores(
    scores: Iterable[Mapping[str, float]],
) -> dict[str, float | int]:
    """Macro-average scores and report the number of valid MASE scales."""
    rows = list(scores)
    if not rows:
        raise ValueError("at least one series score is required")

    for row in rows:
        if not {"mae", "rmse", "mase"}.issubset(row):
            raise ValueError("each series score must contain mae, rmse and mase")
        if not np.isfinite(row["mae"]) or not np.isfinite(row["rmse"]):
            raise ValueError("MAE and RMSE scores must be finite")
        if np.isinf(row["mase"]):
            raise ValueError("MASE scores must be finite or NaN")

    valid_mase = [row["mase"] for row in rows if np.isfinite(row["mase"])]
    return {
        "series_count": len(rows),
        "mae": float(np.mean([row["mae"] for row in rows])),
        "rmse": float(np.mean([row["rmse"] for row in rows])),
        "mase": float(np.mean(valid_mase)) if valid_mase else float("nan"),
        "mase_valid_series": len(valid_mase),
    }


def load_evaluated_forecasts(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Load validated forecasts, attach actuals and derive evaluation fields."""
    if panel is None:
        panel = load_processed_panel()
    actual_columns = [
        *FORECAST_KEYS[1:],
        "sales",
        "is_holiday",
        "onpromotion",
        "sparsity_quartile",
    ]
    actuals = panel[actual_columns].copy()
    frames = []
    for model, path in MODEL_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"saved forecast file is missing: {path}")
        forecasts = pd.read_csv(path, parse_dates=["origin", "date"])
        validate_forecasts(forecasts, panel)
        evaluated = forecasts.merge(
            actuals,
            on=FORECAST_KEYS[1:],
            how="left",
            validate="many_to_one",
        )
        if evaluated["sales"].isna().any():
            raise ValueError(f"saved forecasts do not align with panel actuals: {path}")
        evaluated["model"] = model
        evaluated["horizon_day"] = (evaluated["date"] - evaluated["origin"]).dt.days
        evaluated["absolute_error"] = (evaluated["sales"] - evaluated["forecast"]).abs()
        evaluated["squared_error"] = (evaluated["sales"] - evaluated["forecast"]).pow(2)
        frames.append(evaluated)
    return pd.concat(frames, ignore_index=True)


def score_forecasts(
    evaluated: pd.DataFrame,
    panel: pd.DataFrame,
    excluded_dates: set[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Score each model/origin/series at every nested horizon.

    Each row is a series-origin window. Aggregating these rows gives every
    series and rolling origin equal weight. ``excluded_dates`` is used only for
    the predeclared structural-closure sensitivity analysis.
    """
    required = {"model", "origin", "date", *SERIES_KEYS, "sales", "forecast", "horizon_day"}
    if not required.issubset(evaluated.columns):
        raise ValueError("evaluated forecasts are missing required columns")

    origins = list(pd.DatetimeIndex(evaluated["origin"]).normalize().sort_values().unique())
    histories = {
        (origin, store_nbr, family): group.loc[group["date"] <= origin, "sales"].to_numpy()
        for origin in origins
        for (store_nbr, family), group in panel.groupby(SERIES_KEYS, observed=True)
    }
    rows: list[dict[str, object]] = []
    grouped = evaluated.groupby(["model", "origin", *SERIES_KEYS], observed=True, sort=False)
    for (model, origin, store_nbr, family), group in grouped:
        key = (pd.Timestamp(origin).normalize(), store_nbr, family)
        training = histories[key]
        for horizon in HORIZONS:
            window = group.loc[group["horizon_day"] <= horizon].sort_values("date")
            if excluded_dates:
                window = window.loc[~window["date"].isin(excluded_dates)]
            expected_rows = horizon if not excluded_dates else None
            if window.empty or (expected_rows is not None and len(window) != expected_rows):
                raise ValueError(f"incomplete {horizon}-day window for {key}")
            metrics = score_series(window["sales"], window["forecast"], training)
            rows.append(
                {
                    "model": model,
                    "origin": pd.Timestamp(origin).date().isoformat(),
                    "store_nbr": store_nbr,
                    "family": family,
                    "horizon_days": horizon,
                    "evaluation_days": len(window),
                    **metrics,
                }
            )
    return pd.DataFrame.from_records(rows)


def summarize_scores(scores: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Macro-average series-origin scores for the requested grouping."""
    rows = []
    for keys, group in scores.groupby(group_columns, observed=True, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append(
            dict(zip(group_columns, keys))
            | aggregate_series_scores(group[["mae", "rmse", "mase"]].to_dict("records"))
        )
    return pd.DataFrame.from_records(rows)


def subgroup_metrics(evaluated: pd.DataFrame) -> pd.DataFrame:
    """Summarize row-level MAE/RMSE by group and nested forecast horizon."""
    frames = []
    for column, label in (
        ("is_holiday", "holiday"),
        ("onpromotion", "promotion"),
        ("sparsity_quartile", "sparsity_quartile"),
    ):
        frame = evaluated.copy()
        if column == "onpromotion":
            frame["group"] = np.where(frame[column].gt(0), "promoted", "not_promoted")
        else:
            frame["group"] = frame[column].astype(str).str.lower()
        for horizon in HORIZONS:
            window = frame.loc[frame["horizon_day"].le(horizon)]
            summary = (
                window.groupby(["model", "group"], observed=True)
                .agg(
                    observation_count=("sales", "size"),
                    mae=("absolute_error", "mean"),
                    rmse=("squared_error", lambda values: float(np.sqrt(values.mean()))),
                )
                .reset_index()
            )
            summary["horizon_days"] = horizon
            summary.insert(0, "subgroup", label)
            frames.append(summary)
    return pd.concat(frames, ignore_index=True)


def paired_error_summary(evaluated: pd.DataFrame) -> pd.DataFrame:
    """Compare mean absolute-error differences on identical forecast rows."""
    index = ["origin", "date", *SERIES_KEYS]
    paired = evaluated.pivot(index=index, columns="model", values="absolute_error")
    models = list(MODEL_FILES)
    rows = []
    for index_a, model_a in enumerate(models):
        for model_b in models[index_a + 1 :]:
            difference = paired[model_a] - paired[model_b]
            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "paired_observations": int(difference.notna().sum()),
                    "mean_absolute_error_difference": float(difference.mean()),
                    "better_model": model_a if difference.mean() < 0 else model_b,
                }
            )
    return pd.DataFrame.from_records(rows)


def run_evaluation() -> dict[str, pd.DataFrame]:
    """Evaluate saved forecasts and persist tables for the results notebook."""
    panel = load_processed_panel()
    evaluated = load_evaluated_forecasts(panel)
    scores = score_forecasts(evaluated, panel)
    main_metrics = summarize_scores(scores, ["model", "horizon_days"])

    closure_dates = {pd.Timestamp(day) for day in STRUCTURAL_CLOSURE_DATES}
    sensitivity_scores = score_forecasts(evaluated, panel, excluded_dates=closure_dates)
    sensitivity_metrics = summarize_scores(sensitivity_scores, ["model", "horizon_days"])
    sensitivity_metrics.insert(0, "analysis", "excluding_structural_closures")

    outputs = {
        "model_horizon_metrics": main_metrics,
        "model_horizon_metrics_excluding_closures": sensitivity_metrics,
        "series_origin_scores": scores,
        "subgroup_metrics": subgroup_metrics(evaluated),
        "paired_error_summary": paired_error_summary(evaluated),
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(METRICS_DIR / f"{name}.csv", index=False)
    return outputs


def main() -> None:
    """Run saved-forecast evaluation; this never fits or forecasts a model."""
    outputs = run_evaluation()
    print(f"Wrote {len(outputs)} evaluation tables to {METRICS_DIR}")


if __name__ == "__main__":
    main()
