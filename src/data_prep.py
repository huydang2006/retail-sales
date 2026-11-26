"""Prepare and validate the daily store-family panel and forecast windows."""

from pathlib import Path
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.experiment_config import (
    EXPECTED_SERIES_COUNT,
    HORIZONS,
    ROLLING_ORIGINS,
    SELECTED_FAMILIES,
    SPARSITY_QUARTILES,
    STRUCTURAL_CLOSURE_DATES,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
PANEL_PATH = PROCESSED_DATA_DIR / "daily_panel.csv"
FORECASTS_DIR = PROJECT_ROOT / "results" / "forecasts"
SERIES_KEYS = ["store_nbr", "family"]
PANEL_KEYS = ["date", *SERIES_KEYS]
FORECAST_KEYS = ["origin", "date", *SERIES_KEYS]


def _require_columns(frame: pd.DataFrame, name: str, required: Sequence[str]) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _holiday_store_dates(
    holidays: pd.DataFrame, stores: pd.DataFrame
) -> pd.DataFrame:
    events = holidays.copy()
    events["date"] = pd.to_datetime(events["date"], errors="raise").dt.normalize()
    transferred = events["transferred"].astype(str).str.strip().str.lower().isin(
        {"true", "1"}
    )
    event_type = events["type"].astype(str).str.strip().str.casefold()
    events = events.loc[~transferred & event_type.ne("work day")]

    store_rows = stores[["store_nbr", "city", "state"]]
    all_stores = set(store_rows["store_nbr"])
    state_stores = {
        state: set(group["store_nbr"])
        for state, group in store_rows.groupby("state", dropna=False)
    }
    city_stores = {
        city: set(group["store_nbr"])
        for city, group in store_rows.groupby("city", dropna=False)
    }

    holiday_keys: set[tuple[pd.Timestamp, int]] = set()
    for event_date, locale, locale_name in events[
        ["date", "locale", "locale_name"]
    ].itertuples(index=False, name=None):
        locale_key = str(locale).strip().casefold()
        name = str(locale_name).strip()
        if locale_key == "national":
            matching_stores = all_stores
        elif locale_key == "regional":
            matching_stores = state_stores.get(name, set())
        elif locale_key == "local":
            matching_stores = city_stores.get(name, set())
        else:
            matching_stores = set()
        holiday_keys.update((event_date, store_nbr) for store_nbr in matching_stores)

    return pd.DataFrame(
        sorted(holiday_keys), columns=["date", "store_nbr"]
    ).assign(is_holiday=True)


def build_daily_panel(
    train: pd.DataFrame,
    stores: pd.DataFrame,
    holidays: pd.DataFrame,
) -> pd.DataFrame:
    """Build the complete selected-series panel and leakage-safe metadata."""
    _require_columns(
        train,
        "train",
        ["date", "store_nbr", "family", "sales", "onpromotion"],
    )
    _require_columns(
        stores,
        "stores",
        ["store_nbr", "city", "state", "type", "cluster"],
    )
    _require_columns(
        holidays,
        "holidays",
        ["date", "type", "locale", "locale_name", "transferred"],
    )

    selected = train.loc[train["family"].isin(SELECTED_FAMILIES)].copy()
    if selected.empty:
        raise ValueError("train contains no rows for the selected product families")
    selected["date"] = pd.to_datetime(selected["date"], errors="raise").dt.normalize()
    selected["sales"] = pd.to_numeric(selected["sales"], errors="raise")
    selected["onpromotion"] = pd.to_numeric(
        selected["onpromotion"], errors="raise"
    ).fillna(0)

    if selected.duplicated(PANEL_KEYS).any():
        raise ValueError("train contains duplicate date/store/family keys")
    if selected["sales"].isna().any() or not np.isfinite(selected["sales"]).all():
        raise ValueError("selected sales must contain only finite values")
    if (selected["sales"] < 0).any():
        raise ValueError("selected sales cannot be negative")
    if not np.isfinite(selected["onpromotion"]).all():
        raise ValueError("promotion values must be finite")

    closure_dates = {pd.Timestamp(day) for day in STRUCTURAL_CLOSURE_DATES}
    observed_closure_rows = selected.loc[selected["date"].isin(closure_dates)]
    if (observed_closure_rows["sales"] != 0).any():
        raise ValueError("observed structural closure dates must have zero sales")

    selected_series = selected[SERIES_KEYS].drop_duplicates().sort_values(SERIES_KEYS)
    if set(selected["family"].unique()) != set(SELECTED_FAMILIES):
        raise ValueError("train does not contain every selected product family")
    store_ids = set(stores["store_nbr"])
    if selected_series["store_nbr"].nunique() * len(SELECTED_FAMILIES) != EXPECTED_SERIES_COUNT:
        raise ValueError("selected store count does not match the locked sample")
    for family, family_rows in selected_series.groupby("family"):
        if set(family_rows["store_nbr"]) != store_ids:
            raise ValueError(f"family {family!r} does not cover every store")
    if len(selected_series) != EXPECTED_SERIES_COUNT:
        raise ValueError(
            f"expected {EXPECTED_SERIES_COUNT} selected series, found {len(selected_series)}"
        )

    if stores["store_nbr"].duplicated().any():
        raise ValueError("stores contains duplicate store_nbr values")

    dates = pd.DataFrame(
        {"date": pd.date_range(selected["date"].min(), selected["date"].max(), freq="D")}
    )
    grid = selected_series.merge(dates, how="cross")
    panel = grid.merge(
        selected[PANEL_KEYS + ["sales", "onpromotion"]],
        on=PANEL_KEYS,
        how="left",
        validate="one_to_one",
    )

    missing_sales = panel["sales"].isna()
    unexpected_missing = missing_sales & ~panel["date"].isin(closure_dates)
    if unexpected_missing.any():
        examples = panel.loc[unexpected_missing, PANEL_KEYS].head(3).to_dict("records")
        raise ValueError(f"unexpected missing daily sales rows, examples: {examples}")
    panel.loc[missing_sales, "sales"] = 0.0
    panel.loc[missing_sales, "onpromotion"] = 0.0

    panel = panel.merge(
        stores[["store_nbr", "city", "state", "type", "cluster"]],
        on="store_nbr",
        how="left",
        validate="many_to_one",
    )
    if panel[["city", "state", "type", "cluster"]].isna().any().any():
        raise ValueError("store metadata is missing for one or more selected stores")

    holiday_flags = _holiday_store_dates(holidays, stores)
    panel = panel.merge(
        holiday_flags,
        on=["date", "store_nbr"],
        how="left",
        validate="many_to_one",
    )
    panel["is_holiday"] = panel["is_holiday"].fillna(False).astype(bool)

    panel["day_of_week"] = panel["date"].dt.day_of_week.astype("int8")
    panel["day_of_month"] = panel["date"].dt.day.astype("int8")
    panel["month"] = panel["date"].dt.month.astype("int8")
    panel["day_of_year"] = panel["date"].dt.day_of_year.astype("int16")
    panel["is_weekend"] = panel["day_of_week"].ge(5)

    prevalidation = panel.loc[panel["date"] <= pd.Timestamp(ROLLING_ORIGINS[0])]
    sparsity = (
        prevalidation.groupby(SERIES_KEYS, observed=True)["sales"]
        .apply(lambda values: values.eq(0).mean())
        .rename("zero_sales_rate")
        .reset_index()
    )
    sparsity["rank"] = sparsity["zero_sales_rate"].rank(method="first")
    sparsity["sparsity_quartile"] = pd.qcut(
        sparsity["rank"], q=4, labels=SPARSITY_QUARTILES
    ).astype(str)
    panel = panel.merge(
        sparsity[SERIES_KEYS + ["sparsity_quartile"]],
        on=SERIES_KEYS,
        how="left",
        validate="many_to_one",
    )

    return panel.sort_values(PANEL_KEYS, ignore_index=True)


def load_daily_panel(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load source CSVs and return the validated daily panel."""
    required = ("train.csv", "stores.csv", "holidays_events.csv")
    missing = [filename for filename in required if not (data_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing source files in {data_dir}: {', '.join(missing)}"
        )
    return build_daily_panel(
        pd.read_csv(data_dir / "train.csv"),
        pd.read_csv(data_dir / "stores.csv"),
        pd.read_csv(data_dir / "holidays_events.csv"),
    )


def load_processed_panel(path: Path = PANEL_PATH) -> pd.DataFrame:
    """Load the prepared panel written by this module."""
    if not path.is_file():
        raise FileNotFoundError(
            f"prepared panel not found at {path}; run `python -m src.data_prep` first"
        )
    panel = pd.read_csv(path, parse_dates=["date"])
    if panel.duplicated(PANEL_KEYS).any():
        raise ValueError(f"prepared panel contains duplicate keys: {path}")
    return panel


def split_origin_window(
    panel: pd.DataFrame, origin: pd.Timestamp | str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return training and complete 28-day validation rows for one origin."""
    origin_date = pd.Timestamp(origin).normalize()
    training = panel.loc[panel["date"] <= origin_date].copy()
    validation_end = origin_date + pd.Timedelta(days=max(HORIZONS))
    validation = panel.loc[
        panel["date"].gt(origin_date) & panel["date"].le(validation_end)
    ].copy()

    expected_series = panel[SERIES_KEYS].drop_duplicates()
    if len(training[SERIES_KEYS].drop_duplicates()) != len(expected_series):
        raise ValueError(f"training window at {origin_date.date()} is missing series")
    expected_rows = len(expected_series) * max(HORIZONS)
    if len(validation) != expected_rows:
        raise ValueError(
            f"validation window at {origin_date.date()} has {len(validation)} rows; "
            f"expected {expected_rows}"
        )
    if validation.duplicated(PANEL_KEYS).any():
        raise ValueError(f"validation window at {origin_date.date()} has duplicate keys")
    if (validation.groupby(SERIES_KEYS, observed=True).size() != max(HORIZONS)).any():
        raise ValueError(f"validation window at {origin_date.date()} is not 28 days per series")
    return training, validation


def validate_forecasts(forecasts: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Check forecast coverage, dates, keys, and values against the locked design."""
    required = [*FORECAST_KEYS, "forecast"]
    _require_columns(forecasts, "forecasts", required)
    actual = forecasts.copy()
    actual["origin"] = pd.to_datetime(actual["origin"], errors="raise").dt.normalize()
    actual["date"] = pd.to_datetime(actual["date"], errors="raise").dt.normalize()
    actual["forecast"] = pd.to_numeric(actual["forecast"], errors="raise")

    if actual.duplicated(FORECAST_KEYS).any():
        raise ValueError("forecasts contain duplicate origin/date/store/family keys")
    if set(actual["origin"].unique()) != set(pd.Timestamp(day) for day in ROLLING_ORIGINS):
        raise ValueError("forecasts do not contain exactly the configured origins")
    if not np.isfinite(actual["forecast"]).all():
        raise ValueError("forecast values must be finite")
    if (actual["forecast"] < 0).any():
        raise ValueError("forecast values must be nonnegative")

    expected_series = panel[SERIES_KEYS].drop_duplicates()
    expected_count = len(expected_series) * len(ROLLING_ORIGINS) * max(HORIZONS)
    if len(actual) != expected_count:
        raise ValueError(f"expected {expected_count} forecast rows, found {len(actual)}")

    expected_series_keys = set(expected_series.itertuples(index=False, name=None))
    for origin in ROLLING_ORIGINS:
        origin_date = pd.Timestamp(origin)
        expected_dates = pd.date_range(
            origin_date + pd.Timedelta(days=1),
            periods=max(HORIZONS),
            freq="D",
        )
        observed = actual.loc[actual["origin"].eq(origin_date)]
        if set(observed["date"].unique()) != set(expected_dates):
            raise ValueError(f"forecast dates are incomplete for origin {origin_date.date()}")
        observed_series_keys = set(
            observed[SERIES_KEYS].drop_duplicates().itertuples(index=False, name=None)
        )
        if observed_series_keys != expected_series_keys:
            raise ValueError(f"forecast series coverage is incomplete for {origin_date.date()}")


def save_forecasts(
    forecasts: pd.DataFrame, model_name: str, panel: pd.DataFrame
) -> Path:
    """Validate and save one model's forecast rows."""
    validate_forecasts(forecasts, panel)
    FORECASTS_DIR.mkdir(parents=True, exist_ok=True)
    path = FORECASTS_DIR / f"{model_name}_forecasts.csv"
    forecasts.sort_values(FORECAST_KEYS).to_csv(path, index=False, date_format="%Y-%m-%d")
    return path


def main() -> None:
    """Prepare and persist the selected daily panel."""
    panel = load_daily_panel()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_PATH, index=False, date_format="%Y-%m-%d")
    print(
        f"Prepared {len(panel):,} daily rows for "
        f"{panel[SERIES_KEYS].drop_duplicates().shape[0]} series: {PANEL_PATH}"
    )


if __name__ == "__main__":
    main()
