# Forecast models

These modules implement the three forecasting approaches used in the project. Each exposes `forecast_panel(panel)` and returns forecasts aligned to the shared series, validation origins, and 28-day windows. The configured series, horizons, model settings, and origins live in `src/config.py`; `src/data_prep.py` validates forecasts before they are saved.

## ARIMA (`models_arima.py`)

Fits a separate ARIMA model to each store-family series. It searches p and q from 0 to 2 and d from 0 to 1 using AIC on training data at the earliest validation origin, then reuses that order for later origins. At each origin it refits the selected order on that origin's training history. If a fit fails or does not converge, it reruns order selection using that origin's training data. Seasonal terms are not used; negative predictions are clamped to zero.

## LightGBM (`models_lgbm.py`)

Fits one global one-step model per validation origin and recursively predicts 28 days for all selected series. Predictors include store and family, calendar fields, known-future promotion and holiday indicators, sales lags at 1, 7, 14, 28, and 365 days, and shifted rolling means over 7 and 28 days. Future actual sales are not used to construct recursive inputs. The configured model uses 300 estimators, learning rate 0.05, 31 leaves, and random seed 42; negative predictions are clamped to zero.

## Chronos (`models_chronos.py`)

Uses `amazon/chronos-t5-small` without fine-tuning. For each series and origin, it supplies the latest 512 training days and requests 20 forecast trajectories for the 28-day horizon. The point forecast is the pointwise sample median. Contexts are batched in groups of 32, and negative predictions are clamped to zero.
