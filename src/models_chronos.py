"""Zero-shot Chronos-T5-small forecasts for the selected daily series."""

from typing import Any

import numpy as np
import pandas as pd

from src.data_prep import load_processed_panel, save_forecasts, split_origin_window
from src.experiment_config import (
    CHRONOS_CHECKPOINT,
    CHRONOS_CONTEXT_LENGTH,
    CHRONOS_NUM_SAMPLES,
    HORIZONS,
    ROLLING_ORIGINS,
)


SERIES_KEYS = ["store_nbr", "family"]
BATCH_SIZE = 32


def median_forecasts(samples: np.ndarray) -> np.ndarray:
    """Reduce sampled forecasts to the pointwise median."""
    values = np.asarray(samples, dtype=float)
    if values.ndim != 3 or values.shape[1] == 0:
        raise ValueError("Chronos samples must have shape (series, samples, horizon)")
    if not np.isfinite(values).all():
        raise ValueError("Chronos samples must contain only finite values")
    return np.quantile(values, 0.5, axis=1)


def load_chronos_pipeline() -> Any:
    """Load the confirmed pretrained checkpoint, selecting available hardware."""
    try:
        from chronos import ChronosPipeline
    except ImportError as error:
        raise RuntimeError(
            "Chronos is unavailable; install the pinned requirements before forecasting"
        ) from error
    return ChronosPipeline.from_pretrained(CHRONOS_CHECKPOINT, device_map="auto")


def _predict_contexts(pipeline: Any, contexts: np.ndarray) -> np.ndarray:
    import torch

    forecasts: list[np.ndarray] = []
    for start in range(0, len(contexts), BATCH_SIZE):
        context_batch = torch.as_tensor(
            contexts[start : start + BATCH_SIZE], dtype=torch.float32
        )
        samples = pipeline.predict(
            context_batch,
            prediction_length=max(HORIZONS),
            num_samples=CHRONOS_NUM_SAMPLES,
        )
        sample_array = samples.detach().cpu().numpy()
        forecasts.append(median_forecasts(sample_array))
    return np.concatenate(forecasts, axis=0)


def forecast_panel(panel: pd.DataFrame, pipeline: Any | None = None) -> pd.DataFrame:
    """Forecast all selected series and origins using the same fixed checkpoint."""
    if pipeline is None:
        pipeline = load_chronos_pipeline()

    records: list[dict[str, object]] = []
    horizon = max(HORIZONS)
    for origin in ROLLING_ORIGINS:
        training, validation = split_origin_window(panel, origin)
        history_groups = {
            key: group.sort_values("date")
            for key, group in training.groupby(SERIES_KEYS, sort=False, observed=True)
        }
        validation_groups = {
            key: group.sort_values("date")
            for key, group in validation.groupby(SERIES_KEYS, sort=False, observed=True)
        }
        keys = sorted(history_groups)
        contexts = np.empty((len(keys), CHRONOS_CONTEXT_LENGTH), dtype=np.float32)
        for index, key in enumerate(keys):
            values = history_groups[key]["sales"].to_numpy(dtype=np.float32)
            if values.size < CHRONOS_CONTEXT_LENGTH:
                raise ValueError(
                    f"series {key!r} has fewer than {CHRONOS_CONTEXT_LENGTH} context days"
                )
            contexts[index] = values[-CHRONOS_CONTEXT_LENGTH:]

        predictions = np.maximum(_predict_contexts(pipeline, contexts), 0.0)
        if predictions.shape != (len(keys), horizon):
            raise ValueError("Chronos returned an unexpected forecast shape")

        for index, key in enumerate(keys):
            future = validation_groups.get(key)
            if future is None or len(future) != horizon:
                raise ValueError(f"validation data is incomplete for series {key!r}")
            for row, forecast in zip(future.itertuples(index=False), predictions[index]):
                records.append(
                    {
                        "origin": pd.Timestamp(origin),
                        "date": row.date,
                        "store_nbr": row.store_nbr,
                        "family": row.family,
                        "forecast": float(forecast),
                    }
                )

    return pd.DataFrame.from_records(records)


def main() -> None:
    """Run zero-shot Chronos forecasts and save the aligned forecast table."""
    panel = load_processed_panel()
    forecasts = forecast_panel(panel)
    path = save_forecasts(forecasts, "chronos", panel)
    print(f"Saved Chronos forecasts for {len(ROLLING_ORIGINS)} origins to {path}")


if __name__ == "__main__":
    main()
