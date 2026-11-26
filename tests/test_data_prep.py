import unittest

import pandas as pd

from src.data_prep import build_daily_panel, validate_forecasts
from src.experiment_config import ROLLING_ORIGINS, SELECTED_FAMILIES


def source_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stores = pd.DataFrame(
        [
            {
                "store_nbr": store_nbr,
                "city": f"City-{store_nbr}",
                "state": f"State-{store_nbr % 3}",
                "type": "A",
                "cluster": store_nbr % 5,
            }
            for store_nbr in range(1, 55)
        ]
    )
    train_rows = []
    for store_nbr in stores["store_nbr"]:
        for family_index, family in enumerate(SELECTED_FAMILIES):
            sales = 0.0 if (store_nbr + family_index) % 3 == 0 else 10.0
            for day in ("2013-12-24", "2013-12-26"):
                train_rows.append(
                    {
                        "date": day,
                        "store_nbr": store_nbr,
                        "family": family,
                        "sales": sales,
                        "onpromotion": 0,
                    }
                )
    holidays = pd.DataFrame(
        [
            {
                "date": "2013-12-26",
                "type": "Holiday",
                "locale": "National",
                "locale_name": "Ecuador",
                "transferred": False,
            },
            {
                "date": "2013-12-24",
                "type": "Holiday",
                "locale": "Local",
                "locale_name": "City-1",
                "transferred": False,
            },
        ]
    )
    return pd.DataFrame(train_rows), stores, holidays


class DataPrepTests(unittest.TestCase):
    def test_build_panel_fills_closure_and_adds_calendar_and_sparsity(self) -> None:
        train, stores, holidays = source_frames()

        panel = build_daily_panel(train, stores, holidays)

        self.assertEqual(len(panel), 54 * len(SELECTED_FAMILIES) * 3)
        closure = panel.loc[panel["date"].eq(pd.Timestamp("2013-12-25"))]
        self.assertEqual(len(closure), 54 * len(SELECTED_FAMILIES))
        self.assertTrue(closure["sales"].eq(0).all())
        self.assertTrue(closure["onpromotion"].eq(0).all())
        self.assertEqual(panel["sparsity_quartile"].nunique(), 4)
        national_holiday = panel.loc[panel["date"].eq(pd.Timestamp("2013-12-26"))]
        self.assertTrue(national_holiday["is_holiday"].all())
        local_holiday = panel.loc[
            panel["date"].eq(pd.Timestamp("2013-12-24"))
            & panel["store_nbr"].eq(1)
        ]
        other_store = panel.loc[
            panel["date"].eq(pd.Timestamp("2013-12-24"))
            & panel["store_nbr"].eq(2)
        ]
        self.assertTrue(local_holiday["is_holiday"].all())
        self.assertFalse(other_store["is_holiday"].any())

    def test_build_panel_rejects_nonclosure_gaps(self) -> None:
        train, stores, holidays = source_frames()
        train = train.drop(train.index[0])

        with self.assertRaisesRegex(ValueError, "unexpected missing daily sales"):
            build_daily_panel(train, stores, holidays)

    def test_build_panel_rejects_duplicate_source_keys(self) -> None:
        train, stores, holidays = source_frames()
        train = pd.concat([train, train.iloc[[0]]], ignore_index=True)

        with self.assertRaisesRegex(ValueError, "duplicate date/store/family"):
            build_daily_panel(train, stores, holidays)

    def test_forecast_validation_rejects_missing_origin_date_rows(self) -> None:
        series = pd.DataFrame({"store_nbr": [1], "family": ["GROCERY I"]})
        panel = series.assign(date=pd.Timestamp("2016-09-13"), sales=0.0)
        records = [
            {
                "origin": origin,
                "date": date,
                "store_nbr": 1,
                "family": "GROCERY I",
                "forecast": 0.0,
            }
            for origin in ROLLING_ORIGINS
            for date in pd.date_range(origin + pd.Timedelta(days=1), periods=28)
        ]
        forecasts = pd.DataFrame(records)

        validate_forecasts(forecasts, panel)
        with self.assertRaisesRegex(ValueError, "expected .* forecast rows"):
            validate_forecasts(forecasts.iloc[:-1], panel)


if __name__ == "__main__":
    unittest.main()
