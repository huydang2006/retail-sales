"""Locked series sample and model settings for the forecasting comparison."""

from datetime import date, timedelta


CORE_FAMILIES = (
    "GROCERY I",
    "BEVERAGES",
    "PRODUCE",
    "CLEANING",
    "DAIRY",
)
SPARSITY_STRESS_FAMILIES = (
    "HOME CARE",
    "SCHOOL AND OFFICE SUPPLIES",
)
SELECTED_FAMILIES = CORE_FAMILIES + SPARSITY_STRESS_FAMILIES
EXPECTED_SERIES_COUNT = 378

HORIZONS = (7, 14, 28)
VALIDATION_BLOCK_DAYS = 28
VALIDATION_FOLD_COUNT = 12
FIRST_VALIDATION_ORIGIN = date(2016, 9, 13)
LAST_VALIDATION_ORIGIN = date(2017, 7, 18)
LAST_OBSERVED_TRAINING_DATE = date(2017, 8, 15)
STRUCTURAL_CLOSURE_DATES = (
    date(2013, 12, 25),
    date(2014, 12, 25),
    date(2015, 12, 25),
    date(2016, 12, 25),
)

RANDOM_SEED = 42

CHRONOS_CHECKPOINT = "amazon/chronos-t5-small"
CHRONOS_CONTEXT_LENGTH = 512
CHRONOS_NUM_SAMPLES = 20

ARIMA_P_ORDERS = (0, 1, 2)
ARIMA_D_ORDERS = (0, 1)
ARIMA_Q_ORDERS = (0, 1, 2)

LGBM_LAG_DAYS = (1, 7, 14, 28, 365)
LGBM_ROLLING_WINDOWS = (7, 28)
LGBM_PARAMETERS = {
    "objective": "regression",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "random_state": RANDOM_SEED,
    "verbosity": -1,
}

KNOWN_FUTURE_FEATURES = ("onpromotion", "is_holiday")
UNAVAILABLE_FUTURE_FEATURES = ("dcoilwtico", "transactions")
SPARSITY_QUARTILES = ("Q1", "Q2", "Q3", "Q4")


def rolling_origin_dates(
    last_training_date: date,
    fold_count: int = VALIDATION_FOLD_COUNT,
    step_days: int = VALIDATION_BLOCK_DAYS,
) -> tuple[date, ...]:
    """Return chronological expanding-window cutoffs spaced by ``step_days``."""
    if fold_count < 1:
        raise ValueError("fold_count must be at least 1")
    if step_days < 1:
        raise ValueError("step_days must be at least 1")

    return tuple(
        last_training_date - timedelta(days=step_days * offset)
        for offset in reversed(range(fold_count))
    )


ROLLING_ORIGINS = rolling_origin_dates(LAST_VALIDATION_ORIGIN)

if ROLLING_ORIGINS[0] != FIRST_VALIDATION_ORIGIN:
    raise ValueError("configured validation origins do not match the locked start date")
if ROLLING_ORIGINS[-1] + timedelta(days=max(HORIZONS)) > LAST_OBSERVED_TRAINING_DATE:
    raise ValueError("configured validation horizon exceeds available training labels")
