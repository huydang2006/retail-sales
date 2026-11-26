"""Per-series ARIMA forecasting with training-only AIC order selection."""

import logging
import os
import warnings
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from statsmodels.tsa.arima.model import ARIMA

from src.data_prep import load_processed_panel, save_forecasts, split_origin_window
from src.experiment_config import (
    ARIMA_D_ORDERS,
    ARIMA_P_ORDERS,
    ARIMA_Q_ORDERS,
    HORIZONS,
    ROLLING_ORIGINS,
)


LOGGER = logging.getLogger(__name__)
SERIES_KEYS = ["store_nbr", "family"]
_FIT_ERRORS = (ValueError, np.linalg.LinAlgError, RuntimeError)


def _fit_arima(series: np.ndarray, order: tuple[int, int, int]) -> Any:
    """Fit one ARIMA candidate without emitting convergence warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(series, order=order).fit(
            method_kwargs={"warn_convergence": False}
        )


def _optimizer_converged(fitted: Any) -> bool:
    """Return whether the MLE optimizer reported convergence."""
    retvals = getattr(fitted, "mle_retvals", None)
    if not isinstance(retvals, dict):
        return True
    return bool(retvals.get("converged", True))


def select_arima_order(values: np.ndarray) -> tuple[tuple[int, int, int], Any]:
    """Fit the lowest-AIC ARIMA candidate on one training series.

    Converged candidates are preferred. If no candidate converges with a
    finite AIC, the lowest finite-AIC fit is returned with a warning so a
    single hard series cannot abort the whole panel run.
    """
    series = np.asarray(values, dtype=float)
    if series.ndim != 1 or series.size < 2 or not np.isfinite(series).all():
        raise ValueError("ARIMA training values must be finite and one-dimensional")

    best_order: tuple[int, int, int] | None = None
    best_model: Any = None
    best_aic = float("inf")
    fallback_order: tuple[int, int, int] | None = None
    fallback_model: Any = None
    fallback_aic = float("inf")
    failed_candidates = 0
    unconverged_candidates = 0

    for p, d, q in product(ARIMA_P_ORDERS, ARIMA_D_ORDERS, ARIMA_Q_ORDERS):
        order = (p, d, q)
        try:
            fitted = _fit_arima(series, order)
        except _FIT_ERRORS as error:
            failed_candidates += 1
            LOGGER.debug("ARIMA%s failed: %s", order, error)
            continue

        converged = _optimizer_converged(fitted)
        if not converged:
            unconverged_candidates += 1
        if not np.isfinite(fitted.aic):
            continue
        if converged:
            if fitted.aic < best_aic:
                best_order = order
                best_model = fitted
                best_aic = float(fitted.aic)
        elif fitted.aic < fallback_aic:
            fallback_order = order
            fallback_model = fitted
            fallback_aic = float(fitted.aic)

    if best_order is not None:
        return best_order, best_model
    if fallback_order is not None:
        LOGGER.warning(
            "ARIMA order search: no candidate converged "
            "(%d unconverged, %d fit errors); using lowest finite AIC %s (%.2f)",
            unconverged_candidates,
            failed_candidates,
            fallback_order,
            fallback_aic,
        )
        return fallback_order, fallback_model
    raise RuntimeError(
        "no ARIMA candidate produced a finite AIC "
        f"({failed_candidates} fit errors, {unconverged_candidates} unconverged fits)"
    )


def _select_order(values: np.ndarray) -> tuple[int, int, int]:
    """Run the AIC search and keep only the winning order."""
    order, _fitted = select_arima_order(values)
    return order


def _default_n_jobs() -> int:
    """Pick a worker count that fits this machine's cores and memory."""
    env = os.environ.get("ARIMA_N_JOBS")
    if env:
        return int(env)
    return max(1, min(12, (os.cpu_count() or 2) - 1))


def _forecast_series(
    origin: pd.Timestamp,
    key: tuple[object, object],
    values: np.ndarray,
    future_dates: list[pd.Timestamp],
    order: tuple[int, int, int],
) -> list[dict[str, object]]:
    """Fit one series at one origin with a preselected order and forecast."""
    series = np.asarray(values, dtype=float)
    try:
        fitted = _fit_arima(series, order)
    except _FIT_ERRORS as error:
        LOGGER.debug(
            "ARIMA%s failed for series %r at %s (%s); re-running the order search",
            order,
            key,
            origin.date(),
            error,
        )
        order, fitted = select_arima_order(series)
    else:
        if not _optimizer_converged(fitted):
            LOGGER.debug(
                "ARIMA%s did not converge for series %r at %s; re-running the order search",
                order,
                key,
                origin.date(),
            )
            order, fitted = select_arima_order(series)

    predictions = np.asarray(fitted.forecast(steps=len(future_dates)), dtype=float)
    if predictions.shape != (len(future_dates),):
        raise ValueError(f"ARIMA forecast length mismatch for series {key!r}")
    predictions = np.maximum(predictions, 0.0)
    return [
        {
            "origin": origin,
            "date": date,
            "store_nbr": key[0],
            "family": key[1],
            "forecast": float(prediction),
            "order_p": order[0],
            "order_d": order[1],
            "order_q": order[2],
        }
        for date, prediction in zip(future_dates, predictions)
    ]


def forecast_panel(panel: pd.DataFrame, n_jobs: int | None = None) -> pd.DataFrame:
    """Forecast all selected series at every configured origin.

    The AIC order search runs once per series on the earliest origin's
    training window, which is training-only data for every configured
    origin. Each origin then refits only the selected order on its own
    expanding window before forecasting; if that fit fails or does not
    converge, the origin re-runs the order search for that series. The
    ``ARIMA_N_JOBS`` environment variable overrides the default worker
    count.
    """
    horizon = max(HORIZONS)
    first_origin = pd.Timestamp(ROLLING_ORIGINS[0])
    tasks: list[tuple[pd.Timestamp, tuple[object, object], np.ndarray, list]] = []
    search_values: dict[tuple[object, object], np.ndarray] = {}

    for origin in ROLLING_ORIGINS:
        training, validation = split_origin_window(panel, origin)
        training_groups = {
            key: group.sort_values("date")
            for key, group in training.groupby(SERIES_KEYS, sort=False, observed=True)
        }
        validation_groups = {
            key: group.sort_values("date")
            for key, group in validation.groupby(SERIES_KEYS, sort=False, observed=True)
        }
        origin_ts = pd.Timestamp(origin)

        for key, history in training_groups.items():
            if key not in validation_groups:
                raise ValueError(f"validation data is missing series {key!r}")
            future = validation_groups[key]
            if len(future) != horizon:
                raise ValueError(f"ARIMA forecast length mismatch for series {key!r}")
            values = history["sales"].to_numpy()
            if origin_ts == first_origin:
                search_values[key] = values
            tasks.append((origin_ts, key, values, future["date"].to_list()))

    task_keys = {task[1] for task in tasks}
    if set(search_values) != task_keys:
        missing = sorted(task_keys - set(search_values))
        raise ValueError(f"earliest origin is missing series for the order search: {missing}")

    workers = n_jobs if n_jobs is not None else _default_n_jobs()
    LOGGER.info(
        "ARIMA order search: %d series on %d workers; then %d series-origin fits",
        len(search_values),
        workers,
        len(tasks),
    )
    with parallel_config(backend="loky", inner_max_num_threads=1):
        orders = Parallel(n_jobs=workers, batch_size=4)(
            delayed(_select_order)(values) for values in search_values.values()
        )
        selected_orders = dict(zip(search_values, orders))

        batches = Parallel(n_jobs=workers, batch_size=4)(
            delayed(_forecast_series)(origin, key, values, future_dates, selected_orders[key])
            for origin, key, values, future_dates in tasks
        )

    return pd.DataFrame.from_records(
        [record for batch in batches for record in batch]
    )


def main() -> None:
    """Run ARIMA forecasts and save the aligned forecast table."""
    panel = load_processed_panel()
    forecasts = forecast_panel(panel)
    path = save_forecasts(forecasts, "arima", panel)
    print(f"Saved ARIMA forecasts for {len(ROLLING_ORIGINS)} origins to {path}")


if __name__ == "__main__":
    main()
