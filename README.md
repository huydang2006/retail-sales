# Zero-Shot Foundation Models vs. Classical Forecasting: A Visual Comparison of Chronos, ARIMA and LightGBM on Retail Sales

Final Individual Project, *Research Through Data Visualisation*  
Faculty of Data Science and Artificial Intelligence, College of Technology, National Economics University

- **Author:** Mai Huy Đăng - 11247269
- **Lecturer:** Ngô Thái Hòa
- **Status:** Complete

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

Raw source files are not versioned in this repository because the Kaggle dataset is licensed and may be large. A local working copy may contain them under `data/raw/`.

1. Create a Kaggle account and accept the competition rules.
2. Create a Kaggle API token and place `kaggle.json` in `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`).
3. Open notebooks `01` through `03` in Jupyter or VS Code and run their cells in order. Notebooks `01` and `02` check for all six source files and start the Kaggle downloader if any are missing; `03` only reads the prepared panel, so it stops with a message if `02` has not been run.

The downloader skips the download when all six required CSVs are already in `data/raw/`. Otherwise, it downloads and extracts the competition files using the Kaggle CLI. Kaggle credentials and accepted competition rules are required if files need downloading.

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
│   ├── config.py
│   ├── data_check.py
│   ├── data_prep.py
│   ├── models/
│   │   ├── README.md
│   │   ├── models_arima.py
│   │   ├── models_lgbm.py
│   │   └── models_chronos.py
│   ├── evaluate.py
│   └── plots.py
├── tests/
│   ├── test_evaluate.py
│   ├── test_experiment_config.py
│   ├── test_data_prep.py
│   └── test_models.py
├── results/
│   ├── metrics/
│   ├── forecasts/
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

### Notebook-first workflow

1. Run `01_eda.ipynb` to profile the source data.
2. Run `02_technique_explained.ipynb` to explain data preparation and the configured methods. Its data-preparation section builds `data/processed/daily_panel.csv`, the shared 378-series daily panel that every model is fitted on and scored against, and its method sections describe the rolling design and the three compared models.
3. Run `03_models.ipynb` to load that panel and run ARIMA, LightGBM, and Chronos. It reports and saves each model's runtime to `results/metrics/model_runtimes.csv`.

Forecasts and origin metadata are saved under `results/forecasts/`. The underlying `src/` modules are reusable notebook support; running them directly is optional. Notebook `04_results.ipynb` evaluates the saved forecasts and generates result figures without fitting models. Its output tables and figures must still be reviewed before findings are reported.

### Saved model runs

The three model runs are complete. Each saved forecast file contains 127,008 rows: 378 store-family series × 12 origins × 28 forecast days.

| Model | Status | Runtime (seconds) | Forecast file |
| --- | --- | ---: | --- |
| ARIMA | completed | 453.721 | `results/forecasts/arima_forecasts.csv` |
| LightGBM | completed | 60.838 | `results/forecasts/lightgbm_forecasts.csv` |
| Chronos | completed | 3153.620 | `results/forecasts/chronos_forecasts.csv` |

These values are recorded in `results/metrics/model_runtimes.csv`. The runtimes are from the author's machine. The experiment settings are defined in `src/config.py`; the environment lock is `requirements.txt`. The runtime record does not include an execution timestamp or a snapshot of the Python/package environment actually used.

ARIMA and LightGBM reproduce exactly on a re-run. **Chronos is not seeded** — `RANDOM_SEED = 42` reaches only the LightGBM regressor, and nothing calls `torch.manual_seed`, so sampled trajectories differ slightly each run. Chronos metrics are therefore estimates: a re-run moved 7-day MAE from 295.195 to 295.154 and 7-day MASE from 2.348 to 2.367. Quote Chronos figures as approximate (for example ~2.37) and re-run `04_results.ipynb` after any Chronos re-run.

## 5. Method

1. Prepare daily store-family sales with store metadata, promotions and applicable holiday flags.
2. Compare 378 store-family series across five core families (`GROCERY I`, `BEVERAGES`, `PRODUCE`, `CLEANING`, `DAIRY`) and two sparsity stress cases (`HOME CARE`, `SCHOOL AND OFFICE SUPPLIES`).
3. Use 12 expanding-window origins spaced 28 days apart, from 2016-09-13 through 2017-07-18. Each origin forecasts 28 days; score nested 7-, 14- and 28-day horizons. The final horizon ends on the last labelled training date, 2017-08-15.
4. Treat the four fully absent Christmas dates as structural zero-sales closure days in the main analysis, and report a sensitivity score excluding those dates.
5. Run `amazon/chronos-t5-small` zero-shot with a 512-day context and 20 forecast samples; use the sample median as the point forecast.
6. For each series, select an ARIMA order once using training-only AIC at the earliest validation origin over p,q = 0..2 and d = 0..1, without seasonal terms. Refit that order at each origin; rerun order selection only if the origin's fit fails or does not converge.
7. Train a global LightGBM one-step model and recursively forecast 28 days. Use lags 1, 7, 14, 28 and 365; shifted rolling means over 7 and 28 days; calendar, store and family features; and known-future promotion and holiday indicators. Do not use future oil prices or transactions.
8. Use random seed 42. Retain all 378 series, do not winsorize actual sales, and clamp negative forecasts to zero. Define sparsity quartiles using zero-sales rates observed through the first validation origin.
9. Compute MAE, RMSE and one-step-naive MASE per series-origin window, then macro-average so every series and rolling origin has equal weight. A zero MASE scale is undefined: retain that window for MAE/RMSE, omit it only from MASE, and report the valid-window count.
10. Analyse errors by horizon, holiday, promotion and sales sparsity.

The settings above are fixed for the initial comparison; no model hyperparameter tuning is planned.

## 6. Leakage controls and diagnostics

- Each origin trains only on observations dated on or before that origin.
- LightGBM lag and rolling features are shifted so the target day's sales cannot enter its predictors. Recursive predictions, not actual validation sales, supply future lags.
- Promotions and holiday flags are used only because they are known for future dates. Oil prices and transactions are excluded because they are not known at forecast time.
- ARIMA's initial order search uses only the earliest origin's training data; each origin's fit uses only that origin's training history. Order selection is repeated at an origin only after a fit failure or non-convergence. Chronos is not fine-tuned.
- Keep all series and actual sales values; do not winsorize. Clip negative point forecasts at zero.
- Review residual distributions and forecast traces, then compare errors by horizon, holiday, promotion, family, and pre-validation sparsity quartile. Report the Christmas-date sensitivity separately.
- Public Kaggle test labels are unavailable; final accuracy uses rolling validation.

## 7. Results

There is no universal winner. LightGBM has the lowest average MAE/RMSE at all horizons. After averaging errors across origins per series, LightGBM wins more unique-series MAE comparisons at 7 days; Chronos wins more at 14 and 28 days. LightGBM wins more unique-series RMSE comparisons at every horizon. The notebook computes and displays the counts and win rates by metric and horizon. MASE ranks ARIMA first (2.19/2.21/2.38), Chronos second (~2.37/~2.28/~2.44, approximate because its sampling is unseeded), and LightGBM much higher (12.36/16.80/22.62). Since MASE normalizes each series by its training one-step-naive scale, report it alongside raw-unit metrics; 56 zero-scale windows are excluded, leaving 4,480 valid MASE windows per horizon.

Subgroup MAE favors LightGBM for holiday and promoted rows; Chronos is better on non-promoted rows. LightGBM leads in sparsity quartiles Q1-Q3, while Chronos is better in the sparsest quartile at 14 and 28 days. The subgroup comparisons are descriptive, and raw MAE is scale-dependent.

Notebook `04_results.ipynb` reports the score table, closure-date sensitivity and paired comparisons. Its plotting code creates separate holiday, promotion and sparsity MAE figures, alongside the model-horizon comparison and a representative forecast trace. Re-run the notebook to regenerate and review the current tables and figures.

## 8. Limitations

- **Series subset.** 378 store--family series: all 54 stores for five core families (`GROCERY I`, `BEVERAGES`, `PRODUCE`, `CLEANING`, `DAIRY`) plus two sparsity stress cases (`HOME CARE`, `SCHOOL AND OFFICE SUPPLIES`); the other 26 families are excluded, so results may not transfer to them or to other retailers.
- **Chronos configuration.** Zero-shot `amazon/chronos-t5-small` with a 512-day context and 20 sampled paths (pointwise median), with no fine-tuning and no retail covariates; sampling is unseeded, so Chronos metrics vary slightly between runs.
- **Validation period.** Historical rolling-origin design only: 12 origins from 2016-09-13 to 2017-07-18 with 28-day paths; the public Kaggle test labels are unavailable, so no competition-test score is reported.
- **Tuning and inputs.** No hyperparameter tuning was performed, and the three workflows use unequal information sets: LightGBM receives known-future promotions and holidays, while ARIMA and Chronos use past sales only.
- **Subgroup analysis.** Subgroup MAE is descriptive, scale-dependent, and based on unequal group sizes; it does not establish causality.
- **Compute.** Runtimes are machine-specific wall-clock measurements, not controlled speed benchmarks.

## 9. References

1. Ansari, A. F. et al., "Chronos: Learning the Language of Time Series," *Transactions on Machine Learning Research*, 2024.
2. Hyndman, R. J. and Athanasopoulos, G., *Forecasting: Principles and Practice*, 3rd ed., OTexts, 2021.
3. Ke, G. et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," NeurIPS, 2017.
4. Corporación Favorita, "Store Sales - Time Series Forecasting," Kaggle.

## 10. AI-assistance statement

Before submission, disclose the AI tools and how they were used, then state what outputs the author independently reviewed and verified.

## 11. LaTeX deliverables

The IEEE-style report source is `paper/report.tex`; its bibliography is `paper/references.bib`. The Beamer defence deck is `slides/slides.tex`. Both reuse the figures in `results/figures/` and use XeLaTeX for Vietnamese characters.

Compiled outputs: [report PDF](paper/report.pdf) and [slide PDF](slides/slides.pdf).

From the repository root in PowerShell, compile the PDFs with:

```powershell
Push-Location paper
latexmk -xelatex report.tex
Pop-Location

Push-Location slides
latexmk -xelatex slides.tex
Pop-Location
```

The PDFs are written beside their `.tex` sources. LaTeX build intermediates are ignored by Git.
