import math
import unittest

import pandas as pd

from src.evaluate import aggregate_series_scores, score_series, subgroup_metrics


class EvaluateTests(unittest.TestCase):
    def test_score_series_uses_one_step_naive_training_scale(self) -> None:
        scores = score_series(
            actual=[2, 4],
            forecast=[1, 5],
            training=[0, 2, 4],
        )

        self.assertEqual(scores["mae"], 1.0)
        self.assertEqual(scores["rmse"], 1.0)
        self.assertEqual(scores["mase"], 0.5)

    def test_zero_naive_scale_makes_only_mase_undefined(self) -> None:
        scores = score_series(
            actual=[0, 1],
            forecast=[1, 0],
            training=[0, 0, 0],
        )

        self.assertTrue(math.isnan(scores["mase"]))
        self.assertEqual(scores["mae"], 1.0)

    def test_aggregation_macro_averages_and_reports_mase_coverage(self) -> None:
        result = aggregate_series_scores(
            [
                {"mae": 1.0, "rmse": 1.0, "mase": 0.5},
                {"mae": 3.0, "rmse": 3.0, "mase": float("nan")},
            ]
        )

        self.assertEqual(result["series_count"], 2)
        self.assertEqual(result["mae"], 2.0)
        self.assertEqual(result["rmse"], 2.0)
        self.assertEqual(result["mase"], 0.5)
        self.assertEqual(result["mase_valid_series"], 1)

    def test_invalid_inputs_are_reported(self) -> None:
        with self.assertRaises(ValueError):
            score_series(actual=[1], forecast=[1, 2], training=[0, 1])
        with self.assertRaises(ValueError):
            score_series(actual=[1], forecast=[1], training=[0])
        with self.assertRaises(ValueError):
            aggregate_series_scores([])

    def test_subgroup_metrics_aggregate_nested_horizons(self) -> None:
        evaluated = pd.DataFrame(
            {
                "model": "LightGBM",
                "horizon_day": range(1, 29),
                "sales": 1.0,
                "absolute_error": 2.0,
                "squared_error": 4.0,
                "is_holiday": False,
                "onpromotion": 0,
                "sparsity_quartile": "Q1",
            }
        )

        result = subgroup_metrics(evaluated)
        holiday = result.loc[result["subgroup"].eq("holiday")].sort_values("horizon_days")

        self.assertEqual(holiday["horizon_days"].tolist(), [7, 14, 28])
        self.assertEqual(holiday["observation_count"].tolist(), [7, 14, 28])
        self.assertEqual(holiday["mae"].tolist(), [2.0, 2.0, 2.0])


if __name__ == "__main__":
    unittest.main()
