import unittest
from datetime import date

from src.experiment_config import (
    EXPECTED_SERIES_COUNT,
    HORIZONS,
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

    def test_rolling_origins_are_28_days_apart_and_end_at_training_cutoff(self) -> None:
        self.assertEqual(len(ROLLING_ORIGINS), 12)
        self.assertEqual(ROLLING_ORIGINS[0], date(2016, 10, 11))
        self.assertEqual(ROLLING_ORIGINS[-1], date(2017, 8, 15))
        self.assertTrue(
            all(
                (later - earlier).days == 28
                for earlier, later in zip(ROLLING_ORIGINS, ROLLING_ORIGINS[1:])
            )
        )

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
