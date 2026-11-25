# Zero-Shot Foundation Models vs. Classical Forecasting: A Visual Comparison of Chronos, ARIMA and LightGBM on Retail Sales

Final Individual Project, *Research Through Data Visualisation*  
Faculty of Data Science and Artificial Intelligence, College of Technology, National Economics University

- **Author:** Mai Huy Đăng - 11247269
- **Lecturer:** Ngô Thái Hòa
- **Status:** In development

## 1. Overview

This project compares a pretrained time-series foundation model (Chronos, zero-shot) with ARIMA and LightGBM for daily retail-sales forecasting. Visualisation supports data exploration, method explanation, validation and communication of findings.

**Research family:** D - Temporal, Sequence and Process Analytics.

| Role | Method |
| --- | --- |
| Contemporary | Chronos, pretrained and zero-shot |
| Classical baseline | ARIMA |
| Machine-learning baseline | LightGBM with lags and calendar features |

### Research questions

1. How does Chronos compare with ARIMA and LightGBM on daily store-family sales?
2. How does accuracy change at 7-, 14- and 28-day horizons?
3. Where do models perform worst, especially around holidays, promotions and sparse sales?

Evaluation uses rolling-origin, time-based validation with MAE, RMSE and MASE.

## 2. Data

**Source:** Corporación Favorita, *Store Sales - Time Series Forecasting* (Kaggle)  
**Link:** <https://www.kaggle.com/competitions/store-sales-time-series-forecasting>

The data contains 54 stores and 33 product families from 2013-01-01 to 2017-08-15, plus promotions, holidays, oil prices and transactions.

Raw files are not stored here because the Kaggle dataset is licensed and may be large.

1. Create a Kaggle account and accept the competition rules.
2. Create a Kaggle API token and place `kaggle.json` in `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`).
3. Run `python src/00_download_data.py`.

The downloader skips the download when all six required CSVs are already in `data/raw/`. Otherwise, it downloads and extracts the competition files using the Kaggle CLI. The EDA notebook also checks for these files and runs the downloader when any are missing.

Manual download must place these files in `data/raw/`:

`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`

## 3. Repository structure

The layout below is the intended final structure.

```text
.
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_technique_explained.ipynb
│   ├── 03_models.ipynb
│   └── 04_results.ipynb
├── src/
│   ├── 00_download_data.py
│   ├── experiment_config.py
│   ├── data_prep.py
│   ├── models_arima.py
│   ├── models_lgbm.py
│   ├── models_chronos.py
│   ├── evaluate.py
│   └── plots.py
├── tests/
│   ├── test_evaluate.py
│   └── test_experiment_config.py
├── results/
│   ├── metrics/
│   └── figures/
├── paper/
└── slides/
```

## 4. Reproduce

### Environment

The pinned environment targets Python 3.13.5.

```powershell
git clone https://github.com/huydang2006/retail-sales.git
cd retail-sales
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

`requirements.txt` pins the direct and transitive dependencies for the Python 3.13.5 environment.

Chronos weights download on first use. GPU acceleration is optional.

### Pipeline

```powershell
python src/00_download_data.py
python src/data_prep.py
python src/models_arima.py
python src/models_lgbm.py
python src/models_chronos.py
python src/evaluate.py
```

Open notebooks `01` through `04` in order to inspect and regenerate the analysis figures.

## 5. Method

1. Merge sales with dates, promotions, holidays, oil prices and store metadata.
2. Compare 378 store-family series across five core families (`GROCERY I`, `BEVERAGES`, `PRODUCE`, `CLEANING`, `DAIRY`) and two sparsity stress cases (`HOME CARE`, `SCHOOL AND OFFICE SUPPLIES`).
3. Use 12 expanding-window origins spaced 28 days apart, from 2016-10-11 through 2017-08-15. Each origin forecasts 28 days; score nested 7-, 14- and 28-day horizons.
4. Treat the four fully absent Christmas dates as structural zero-sales closure days in the main analysis, and report a sensitivity score excluding those dates.
5. Fit ARIMA per series, train LightGBM globally, and run Chronos in zero-shot mode.
6. Compute MAE, RMSE and one-step-naive MASE per series, then macro-average across series. A zero MASE scale is undefined: retain that series for MAE/RMSE, omit it only from MASE, and report the valid-series count.
7. Analyse errors by horizon, holiday, promotion and sales sparsity.

The Chronos checkpoint, ARIMA order-selection rule, LightGBM hyperparameters and seed remain to be fixed.

## 6. Assumption and quality checks

- No random data splitting or future information.
- LightGBM features must be available at forecast time.
- Every model uses the same series, windows and horizons.
- Profile missing values, duplicate dates, outliers and sparse series.
- Inspect forecast traces, residual distributions and subgroup error patterns.
- Public Kaggle test labels are unavailable; final accuracy uses rolling validation.

## 7. Results

Pending experiment results.

Required outputs:

- MAE, RMSE and MASE table by model and horizon;
- model comparison across 7, 14 and 28 days;
- error comparison for holidays, promotions and sparse families;
- representative actual-versus-forecast chart.

## 8. Limitations

Document the final series subset, Chronos model size, zero-shot setting, validation period, compute constraints and any subgroup limitations.

## 9. References

1. Ansari, A. F. et al., "Chronos: Learning the Language of Time Series," *Transactions on Machine Learning Research*, 2024.
2. Hyndman, R. J. and Athanasopoulos, G., *Forecasting: Principles and Practice*, 3rd ed., OTexts, 2021.
3. Ke, G. et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," NeurIPS, 2017.
4. Corporación Favorita, "Store Sales - Time Series Forecasting," Kaggle.

## 10. AI-assistance statement

Before submission, disclose the AI tools and how they were used, then state what outputs the author independently reviewed and verified.
