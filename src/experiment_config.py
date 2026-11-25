"""Locked series sample and rolling-origin design for the model comparison."""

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
LAST_TRAINING_DATE = date(2017, 8, 15)
STRUCTURAL_CLOSURE_DATES = (
    date(2013, 12, 25),
    date(2014, 12, 25),
    date(2015, 12, 25),
    date(2016, 12, 25),
)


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


ROLLING_ORIGINS = rolling_origin_dates(LAST_TRAINING_DATE)
