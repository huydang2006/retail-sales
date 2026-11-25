"""Evaluate forecasts with macro-averaged MAE, RMSE and MASE."""

from collections.abc import Iterable, Mapping

import numpy as np
from numpy.typing import ArrayLike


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
    """Macro-average per-series scores and report MASE coverage."""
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


def main() -> None:
    """Provide the entry point for evaluation."""
    print("Forecast loading and evaluation orchestration are not implemented yet.")


if __name__ == "__main__":
    main()
