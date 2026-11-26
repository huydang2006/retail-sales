import unittest

import numpy as np
import pandas as pd

from src.data_prep import split_origin_window
from src.models.models_arima import select_arima_order
from src.models.models_chronos import _predict_contexts, median_forecasts
from src.models.models_lgbm import (
    FEATURE_COLUMNS,
    _categorical_categories,
    _forecast_origin,
    _fit_global_model,
    _set_categories,
    build_training_features,
)


class ModelTests(unittest.TestCase):
    def test_chronos_uses_pointwise_sample_median(self) -> None:
        samples = np.array(
            [
                [[1.0, 3.0], [4.0, 5.0], [7.0, 9.0]],
                [[2.0, 6.0], [4.0, 8.0], [6.0, 10.0]],
            ]
        )

        np.testing.assert_allclose(
            median_forecasts(samples),
            [[4.0, 5.0], [4.0, 8.0]],
        )

    def test_chronos_rejects_nonfinite_samples(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            median_forecasts(np.array([[[np.nan]]]))

    def test_chronos_batches_context_and_returns_median_forecasts(self) -> None:
        import torch

        class FakePipeline:
            def predict(
                self,
                context: torch.Tensor,
                prediction_length: int,
                num_samples: int,
            ) -> torch.Tensor:
                values = torch.arange(num_samples, dtype=torch.float32)
                return values.view(1, num_samples, 1).expand(
                    len(context), num_samples, prediction_length
                )

        predictions = _predict_contexts(
            FakePipeline(),
            np.ones((2, 8), dtype=np.float32),
        )

        self.assertEqual(predictions.shape, (2, 28))
        np.testing.assert_allclose(predictions, 9.5)

    def test_lightgbm_rolling_features_exclude_target_day(self) -> None:
        training = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=400),
                "store_nbr": 1,
                "family": "GROCERY I",
                "sales": np.arange(1.0, 401.0),
            }
        )

        features = build_training_features(training).reset_index(drop=True)

        self.assertEqual(features.loc[7, "lag_1"], 7.0)
        self.assertEqual(features.loc[7, "rolling_mean_7"], 4.0)
        self.assertEqual(features.loc[365, "lag_365"], 1.0)

    def test_lightgbm_fits_and_predicts_with_categorical_features(self) -> None:
        dates = pd.date_range("2020-01-01", periods=420)
        training = pd.DataFrame(
            {
                "date": dates,
                "store_nbr": 1,
                "family": "GROCERY I",
                "sales": 20 + np.sin(np.arange(420) / 8),
                "day_of_week": dates.day_of_week,
                "day_of_month": dates.day,
                "month": dates.month,
                "day_of_year": dates.day_of_year,
                "is_weekend": dates.day_of_week >= 5,
                "is_holiday": False,
                "onpromotion": 0,
            }
        )
        categories = _categorical_categories(training)

        model = _fit_global_model(training, categories)
        features = build_training_features(training).dropna(subset=FEATURE_COLUMNS)
        typed_features = _set_categories(features, categories)
        prediction = model.predict(typed_features[FEATURE_COLUMNS].tail(1))

        self.assertEqual(prediction.shape, (1,))
        self.assertTrue(np.isfinite(prediction).all())

    def test_lightgbm_recursively_forecasts_complete_horizon(self) -> None:
        dates = pd.date_range("2020-01-01", periods=420)
        training = pd.DataFrame(
            {
                "date": dates,
                "store_nbr": 1,
                "family": "GROCERY I",
                "sales": 20 + np.sin(np.arange(420) / 8),
                "day_of_week": dates.day_of_week,
                "day_of_month": dates.day,
                "month": dates.month,
                "day_of_year": dates.day_of_year,
                "is_weekend": dates.day_of_week >= 5,
                "is_holiday": False,
                "onpromotion": 0,
            }
        )
        future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=28)
        validation = pd.DataFrame(
            {
                "date": future_dates,
                "store_nbr": 1,
                "family": "GROCERY I",
                "sales": 999.0,
                "day_of_week": future_dates.day_of_week,
                "day_of_month": future_dates.day,
                "month": future_dates.month,
                "day_of_year": future_dates.day_of_year,
                "is_weekend": future_dates.day_of_week >= 5,
                "is_holiday": False,
                "onpromotion": 0,
            }
        )

        forecasts = _forecast_origin(
            training,
            validation,
            pd.concat([training, validation], ignore_index=True),
            pd.Timestamp(dates[-1]),
        )

        self.assertEqual(len(forecasts), 28)
        self.assertTrue(all(row["forecast"] >= 0 for row in forecasts))
        self.assertEqual(
            {row["date"] for row in forecasts},
            set(future_dates),
        )

    def test_arima_order_selection_returns_a_fitted_model(self) -> None:
        values = np.sin(np.arange(80, dtype=float) / 5.0)

        order, fitted = select_arima_order(values)

        self.assertEqual(len(order), 3)
        self.assertTrue(np.isfinite(fitted.aic))
        self.assertEqual(len(fitted.forecast(steps=7)), 7)

    def test_origin_split_uses_only_history_and_complete_future_days(self) -> None:
        origin = pd.Timestamp("2020-01-01")
        dates = pd.date_range(origin, periods=29, freq="D")
        panel = pd.DataFrame(
            {
                "date": dates,
                "store_nbr": 1,
                "family": "GROCERY I",
                "sales": np.arange(29, dtype=float),
            }
        )

        training, validation = split_origin_window(panel, origin)

        self.assertTrue(training["date"].le(origin).all())
        self.assertEqual(len(validation), 28)
        self.assertEqual(validation["date"].min(), origin + pd.Timedelta(days=1))
        self.assertEqual(validation["date"].max(), origin + pd.Timedelta(days=28))


if __name__ == "__main__":
    unittest.main()
