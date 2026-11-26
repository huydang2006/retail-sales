import unittest
from datetime import date, timedelta

from src.experiment_config import (
    ARIMA_D_ORDERS,
    ARIMA_P_ORDERS,
    ARIMA_Q_ORDERS,
    CHRONOS_CHECKPOINT,
    CHRONOS_CONTEXT_LENGTH,
    CHRONOS_NUM_SAMPLES,
    EXPECTED_SERIES_COUNT,
    FIRST_VALIDATION_ORIGIN,
    HORIZONS,
    LAST_OBSERVED_TRAINING_DATE,
    LAST_VALIDATION_ORIGIN,
    LGBM_LAG_DAYS,
    LGBM_ROLLING_WINDOWS,
    RANDOM_SEED,
    ROLLING_ORIGINS,
    SELECTED_FAMILIES,
    STRUCTURAL_CLOSURE_DATES,
    rolling_origin_dates,
)


class ExperimentConfigTests(unittest.TestCase):
    def test_locked_design_has_expected_sample_and_horizons(self) -> None:
        self.assertEqual(len(SELECTED_FAMILIES), 7)
        self.assertEqual(EXPECTED_SERIES_COUNT, 378)
        self.assertEqual(HORIZONS, (7, 14, 28))

    def test_rolling_origins_are_28_days_apart_and_have_complete_actual_windows(self) -> None:
        self.assertEqual(len(ROLLING_ORIGINS), 12)
        self.assertEqual(ROLLING_ORIGINS[0], FIRST_VALIDATION_ORIGIN)
        self.assertEqual(FIRST_VALIDATION_ORIGIN, date(2016, 9, 13))
        self.assertEqual(ROLLING_ORIGINS[-1], LAST_VALIDATION_ORIGIN)
        self.assertEqual(LAST_VALIDATION_ORIGIN, date(2017, 7, 18))
        self.assertEqual(
            (LAST_VALIDATION_ORIGIN - ROLLING_ORIGINS[0]).days,
            28 * (len(ROLLING_ORIGINS) - 1),
        )
        self.assertEqual(LAST_VALIDATION_ORIGIN + timedelta(days=28), LAST_OBSERVED_TRAINING_DATE)
        self.assertTrue(
            all(
                (later - earlier).days == 28
                for earlier, later in zip(ROLLING_ORIGINS, ROLLING_ORIGINS[1:])
            )
        )

    def test_confirmed_model_settings_are_locked(self) -> None:
        self.assertEqual(CHRONOS_CHECKPOINT, "amazon/chronos-t5-small")
        self.assertEqual(CHRONOS_CONTEXT_LENGTH, 512)
        self.assertEqual(CHRONOS_NUM_SAMPLES, 20)
        self.assertEqual(ARIMA_P_ORDERS, (0, 1, 2))
        self.assertEqual(ARIMA_D_ORDERS, (0, 1))
        self.assertEqual(ARIMA_Q_ORDERS, (0, 1, 2))
        self.assertEqual(LGBM_LAG_DAYS, (1, 7, 14, 28, 365))
        self.assertEqual(LGBM_ROLLING_WINDOWS, (7, 28))
        self.assertEqual(RANDOM_SEED, 42)

    def test_rolling_origin_inputs_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            rolling_origin_dates(date(2017, 8, 15), fold_count=0)
        with self.assertRaises(ValueError):
            rolling_origin_dates(date(2017, 8, 15), step_days=0)

    def test_structural_closure_dates_are_explicit(self) -> None:
        self.assertEqual(len(STRUCTURAL_CLOSURE_DATES), 4)
        self.assertTrue(all(day.month == 12 and day.day == 25 for day in STRUCTURAL_CLOSURE_DATES))


if __name__ == "__main__":
    unittest.main()
