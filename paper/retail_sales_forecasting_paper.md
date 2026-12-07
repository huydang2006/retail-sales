# Zero-Shot Foundation Models versus Classical and Feature-Based Forecasting for Daily Retail Sales

Faculty of Data Science and Artificial Intelligence, National Economics University

- **Author:** Mai Huy Đăng - 11247269
- **Lecturer:** Ngô Thái Hòa

## Abstract

This study uses visual summaries to explore Corporación Favorita's retail data, prepare a daily panel, and compare forecast paths and errors. Six source CSVs provide sales, store, calendar, promotion, oil, and transaction data. Three workflows forecast 378 store-family series over 12 rolling origins at 7-, 14-, and 28-day horizons. LightGBM has the lowest macro-averaged mean absolute error (MAE) and root mean squared error (RMSE); at 28 days, MAE is 307.3 sales units, versus 332.2 for Chronos and 449.9 for ARIMA. ARIMA has the lowest mean absolute scaled error (MASE), while Chronos wins more series-level MAE comparisons at longer horizons. Charts by horizon, promotion, holiday, and sparsity show that rankings vary by comparison.

**Keywords—** time-series forecasting; retail sales; Chronos; ARIMA; LightGBM; data visualization; rolling-origin validation

## I. Introduction

Retail sales vary by store, family, calendar, promotions, and intermittent demand. This analysis moves from data quality and sales patterns to forecast paths and error comparisons. Chronos is pretrained [1], but here it does not use retail-specific promotion or holiday information.

The analysis uses the Corporación Favorita Store Sales dataset [4] and addresses three questions:

1. How does zero-shot Chronos compare with ARIMA and LightGBM for daily store-family retail-sales forecasts?
2. How do the comparisons change across 7-, 14-, and 28-day horizons?
3. Where do the models perform least well, particularly for holidays, promotions, and sparse sales series?

All models use the same series, origins, and target dates. Subgroup charts answer a different question from the macro-averaged scores.

## II. Data and Methodology

### A. Raw data and exploratory profile

The source is the *Store Sales—Time Series Forecasting* dataset released by Corporación Favorita through Kaggle [4]. Its six CSV files have different roles:

*Table I. Inventory of source CSV files.*

| File | Rows × columns | Missing cells | Duplicate rows | Columns and purpose |
| --- | ---: | ---: | ---: | --- |
| `train.csv` | 3,000,888 × 6 | 0 | 0 | `id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion`; historical sales and promotions. |
| `test.csv` | 28,512 × 5 | 0 | 0 | `id`, `date`, `store_nbr`, `family`, `onpromotion`; future competition dates, without sales labels. |
| `stores.csv` | 54 × 5 | 0 | 0 | `store_nbr`, `city`, `state`, `type`, `cluster`; store metadata. |
| `oil.csv` | 1,218 × 2 | 43 | 0 | `date`, `dcoilwtico`; daily oil-price context. |
| `holidays_events.csv` | 350 × 6 | 0 | 0 | `date`, `type`, `locale`, `locale_name`, `description`, `transferred`; holiday and event calendar. |
| `transactions.csv` | 83,488 × 3 | 0 | 0 | `date`, `store_nbr`, `transactions`; store-level daily transaction counts. |

Only `oil.csv` has missing cells (43; 1.77%); no file has exact duplicate rows. Train/test business keys and store/transaction keys are unique. `test.csv` (16–31 August 2017) lacks `sales` labels, so forecasts are evaluated on earlier labelled training dates. Oil and transaction data are unused because their future values are unknown; their missing values therefore need no imputation.

The training file has 3,000,888 rows for 54 stores and 33 families. Four Christmas dates are wholly absent (7,128 rows). Sales are right-skewed: 31.3% of rows are zero, median sales are 11 units, and the 99th percentile is 5,507. Figure 1 shows the log-scale distribution and central range.

![Daily sales distribution and central range from the EDA.](../results/figures/daily_sales_distribution.png)

*Fig. 1. Daily sales are right-skewed: the histogram uses log(1 + sales), while the boxplot hides outliers to make the central range visible.*

### B. Panel construction

The panel unit is store × family × date. It retains seven families across all 54 stores: five core families (`GROCERY I`, `BEVERAGES`, `PRODUCE`, `CLEANING`, `DAIRY`) and two sparsity cases (`HOME CARE`, `SCHOOL AND OFFICE SUPPLIES`), giving 378 series. Figure 2 shows family sales and zero-sales share.

![Total sales and zero-sales share by product family.](../results/figures/family_sales_and_sparsity.png)

*Fig. 2. Total sales (left) and zero-sales share (right) by family. Blue bars and bold labels mark the seven selected families; gray marks families not used in forecasting.*

Preparation cross-joins the 378 series with 1,688 dates (1 Jan 2013–15 Aug 2017), producing 638,064 rows. The four wholly absent Christmas dates are treated as zero-sales, zero-promotion closures. This is not a general fill rule: any other missing daily key fails validation.

The panel adds store metadata, calendar fields, promotion counts, holiday flags, and sparsity quartiles. Holiday flags omit transferred events and `Work Day`, then match events to stores by locale. Quartiles use data through the first origin only. Store metadata is retained, though LightGBM uses store/family IDs rather than every metadata field.

*Table II. Prepared panel columns.*

| Panel column(s) | Meaning |
| --- | --- |
| `store_nbr`, `family`, `date` | Unique store-family-day key. |
| `sales` | Target: units sold. |
| `onpromotion` | Number of promoted items. |
| `city`, `state`, `type`, `cluster` | Store metadata. |
| `is_holiday` | Locale-matched holiday indicator for the store. |
| `day_of_week`, `day_of_month`, `month`, `day_of_year`, `is_weekend` | Calendar features. |
| `sparsity_quartile` | Pre-validation zero-sales quartile: Q1 densest to Q4 sparsest. |

The final seven rows (`tail(7)`) show the selected families for store 54 on the last training date. Unlike the initial zero-sales rows, this example includes varied sales and promotion values.

*Table III. Compact view of the prepared panel's `tail(7)`. Weekday 1 is Tuesday in the notebook's Monday-zero encoding.*

| Row | Store | Family | Date | Sales | Promotion count | Holiday | Weekday | Sparsity |
| ---: | ---: | --- | --- | ---: | ---: | --- | ---: | --- |
| 638057 | 54 | BEVERAGES | 2017-08-15 | 4,332.000 | 23 | No | 1 | Q2 |
| 638058 | 54 | CLEANING | 2017-08-15 | 1,415.000 | 22 | No | 1 | Q2 |
| 638059 | 54 | DAIRY | 2017-08-15 | 261.000 | 10 | No | 1 | Q2 |
| 638060 | 54 | GROCERY I | 2017-08-15 | 4,235.000 | 44 | No | 1 | Q2 |
| 638061 | 54 | HOME CARE | 2017-08-15 | 202.000 | 7 | No | 1 | Q3 |
| 638062 | 54 | PRODUCE | 2017-08-15 | 915.371 | 76 | No | 1 | Q3 |
| 638063 | 54 | SCHOOL AND OFFICE SUPPLIES | 2017-08-15 | 0.000 | 0 | No | 1 | Q4 |

### C. Forecasting design and leakage controls

Twelve expanding-window origins, 28 days apart, run from 13 September 2016 to 18 July 2017. At each origin, models use only data available up to that date and forecast 28 days. Nested scores use days 1–7, 1–14, and 1–28: 4,536 series-origin windows per horizon and 127,008 forecast rows per model.

Past sales are available to all models. LightGBM also receives planned promotions and holidays; future oil prices and transactions are excluded. Its lag/rolling features are shifted, and recursive forecasts use predictions, never actual validation sales.

```text
One rolling origin (example: 13 Sep 2016)

past sales and features                 forecast days
<-------------------------------------->| 1-7 | 8-14 | 15------28 |
                                        

Next origin is 28 days later; its training history expands through that date.
Repeat for 12 origins, ending at 18 Jul 2017.
```

*Fig. 3. Rolling-origin design. All methods use the same origin and 28-day path; the 7- and 14-day scores use prefixes of that path.*

![Representative actual and forecast paths for the selected store-family series at the first validation origin.](../results/figures/representative_forecast_trace.png)

*Fig. 4. A representative actual-versus-forecast trace from the first origin. It illustrates one series, not the full panel.*

### D. Model workflows

The models use different mechanisms and inputs. ARIMA and Chronos use past sales only; LightGBM also uses store/family, calendar, and known-future promotion and holiday features. This compares configured workflows, not identical information sets.

**Chronos.** Chronos is a pretrained T5 encoder-decoder adapted for time series [1]. It converts numerical history into tokens; its encoder reads the sequence and its decoder generates future tokens. Here, `amazon/chronos-t5-small` receives the most recent 512 sales values per series and produces 20 sampled 28-day paths. The pointwise median is used and negative forecasts are clamped to zero. It is zero-shot: no Favorita fitting or promotion, holiday, or store features.

```text
512 past sales -> scale/tokenize -> T5 encoder -> T5 decoder -> 20 paths
                                                               |
                                                        pointwise median
                                                               |
                                                         28-day forecast
```

**ARIMA.** ARIMA uses past values (autoregression), differencing (integration), and past forecast errors (moving average) [2]. One non-seasonal model is fit per series. At the first origin, 18 p, d, q combinations (p and q from 0 to 2; d from 0 to 1) are compared by training-only Akaike information criterion (AIC). The selected order is reused and refit at later origins, unless a fit fails or does not converge. It forecasts 28 days without external features.

```text
series history -> compare 18 ARIMA orders by AIC -> fit selected order
                                                    |
                                              28-day forecast
```

**LightGBM.** Gradient boosting adds trees sequentially, with later trees improving the combined predictions [3]. One global one-step model is fit per origin across all series. Inputs are sales lags (1, 7, 14, 28, 365 days), shifted 7- and 28-day means, calendar, store and family fields, and known-future promotion and holiday indicators. The model uses 300 trees, learning rate 0.05, 31 leaves, and seed 42. It predicts one day at a time, feeding each prediction back into the history; errors may accumulate over 28 days.

```text
all-series lag, calendar and known-future features -> global boosted trees
                                                        |
                                             predict day 1; feed back
                                                        |
                                             predict days 2 through 28
```

*Fig. 5. Simplified model workflow diagrams. They show the project-level input and forecast steps, not every internal model layer.*

### E. Evaluation metrics

For each series, origin, and horizon, let $y_t$ be actual sales, $\hat y_t$ the forecast, and $e_t=y_t-\hat y_t$. Here, $H$ is 7, 14, or 28 days.

The standard error definitions below follow Hyndman and Athanasopoulos [2].

***Errors in sales units***

$$
\begin{aligned}
\mathrm{MAE}_H &= \frac{1}{H}\sum_{t=1}^{H}|e_t|,\\
\mathrm{RMSE}_H &= \sqrt{\frac{1}{H}\sum_{t=1}^{H}e_t^2}.
\end{aligned}
$$

MAE is the average absolute error. RMSE is also in sales units, but gives large errors more weight.

***Error relative to the training-series scale***

$$
\mathrm{Scale} = \frac{1}{T-1}\sum_{t=2}^{T}|y_t^{\mathrm{train}}-y_{t-1}^{\mathrm{train}}|,
\qquad
\mathrm{MASE}_H = \frac{\mathrm{MAE}_H}{\mathrm{Scale}},
$$

where $T$ is the number of training days. MASE compares forecast error with the mean one-day change in the training series; it is not the measured error of a 7-, 14-, or 28-day naive forecast.

**Aggregation.** Scores are calculated for each model × series × origin × horizon, then macro-averaged so each window has equal weight in Table V. Fifty-six windows have a zero MASE scale: they remain in MAE/RMSE, while 4,480 valid windows contribute to MASE. Small scales can inflate MASE, so interpret it alongside raw-unit errors.

## III. Results

### A. Model runtimes

Table IV reports wall-clock time for fitting and generating all 127,008 forecasts per model. The ARIMA time includes its training-only AIC search; Chronos includes pipeline initialization and any first-use checkpoint download. These are machine-specific timings, not general speed benchmarks.

*Table IV. Runtime and forecast output from the model-run notebook.*

| Model | Status | Runtime (seconds) | Forecast rows |
| --- | --- | ---: | ---: |
| ARIMA | Completed | 453.7 | 127,008 |
| LightGBM | Completed | 60.8 | 127,008 |
| Chronos | Completed | 3,153.6 | 127,008 |

### B. Main horizon comparison

Table V shows LightGBM has the lowest MAE and RMSE at every horizon. Its 7-day MAE (258.7) is 12.3% below Chronos (295.2) and 40.5% below ARIMA (434.7). Chronos ranks second on both metrics at all horizons.

***Table V. Macro-averaged accuracy by model and horizon***

| Model | Horizon (days) | MAE | RMSE | MASE | Valid MASE windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 7 | 434.7 | 539.1 | **2.19** | 4,480 |
| Chronos | 7 | 295.2 | 382.9 | 2.37 | 4,480 |
| LightGBM | 7 | **258.7** | **323.9** | 12.36 | 4,480 |
| ARIMA | 14 | 438.3 | 553.4 | **2.21** | 4,480 |
| Chronos | 14 | 293.3 | 394.8 | 2.28 | 4,480 |
| LightGBM | 14 | **262.8** | **338.2** | 16.80 | 4,480 |
| ARIMA | 28 | 449.9 | 578.5 | **2.38** | 4,480 |
| Chronos | 28 | 332.2 | 466.1 | 2.44 | 4,480 |
| LightGBM | 28 | **307.3** | **409.2** | 22.62 | 4,480 |

![MAE and RMSE comparisons across models and forecast horizons.](../results/figures/model_horizon_comparison.png)

*Fig. 6. LightGBM has the lowest macro-averaged raw-unit errors at all horizons. Read with Table V, since MASE gives a materially different ranking.*

MASE reverses the ordering: ARIMA is lowest (2.19, 2.21, 2.38), followed by Chronos (~2.37, 2.28, 2.44), while LightGBM is higher (12.36, 16.80, 22.62). Small one-day changes in sparse series can inflate per-window ratios; MASE is not a same-horizon naive forecast comparison.

Chronos values are approximate because its sampling process was not explicitly seeded; a rerun can shift its metrics slightly. ARIMA and LightGBM reproduced exactly under the recorded implementation.

Excluding structural closures leaves 7- and 14-day results unchanged. At 28 days, MAE increases slightly for ARIMA (449.9 to 446.0), Chronos (332.2 to 327.1), and LightGBM (307.3 to 304.1); rankings do not change.

### C. Series-level comparisons

After averaging across origins per series, LightGBM wins MAE on 201/378 series at 7 days; Chronos leads at 14 and 28 days (195 and 203 series). LightGBM wins RMSE most often at all horizons (239, 208, 202 series). These are descriptive series-level counts, not independent tests.

### D. Subgroup results

Unlike Table V, subgroup MAE pools forecast rows within each group and horizon. At 28 days there are 8,918 holiday and 118,090 non-holiday rows. Holiday errors are higher for all models; LightGBM is lowest in both groups (holiday MAE: 568.1, versus 616.5 for ARIMA and 707.6 for Chronos). These associations are descriptive, not causal.

*Table VI. Forecast-row counts in each subgroup at the 28-day horizon. Counts are the same for all models.*

| Subgroup | Group | Forecast rows |
| --- | --- | ---: |
| Holiday | Yes | 8,918 |
| Holiday | No | 118,090 |
| Promotion | Promoted | 106,287 |
| Promotion | Not promoted | 20,721 |
| Sparsity | Q1 | 31,920 |
| Sparsity | Q2 | 31,584 |
| Sparsity | Q3 | 31,584 |
| Sparsity | Q4 | 31,920 |

![MAE by holiday status and forecast horizon.](../results/figures/holiday_mae_comparison.png)

*Fig. 7. Holiday observations are harder to forecast for every model. LightGBM has the lowest MAE in both holiday groups, although the holiday group has far fewer observations.*

For promoted rows, LightGBM has the lowest MAE at all horizons. For non-promoted rows, Chronos is lower: 23.5 versus 54.4 for LightGBM at 7 days, and 116.3 versus 158.2 at 28 days. This is descriptive and does not show that promotions cause the differences.

![MAE by promotion status and forecast horizon.](../results/figures/promotion_mae_comparison.png)

*Fig. 8. LightGBM leads on promoted observations, whereas Chronos has lower MAE on non-promoted observations.*

LightGBM has lower MAE in Q1–Q3. In sparsest Q4, LightGBM leads slightly at 7 days (129.9 versus 132.0), but Chronos leads at 14 and 28 days (132.3 versus 145.8; 144.7 versus 177.4). These are raw sales-unit comparisons.

![MAE by pre-validation sales-sparsity quartile and forecast horizon.](../results/figures/sparsity_mae_comparison.png)

*Fig. 9. LightGBM leads in Q1–Q3, while Chronos has lower long-horizon MAE in the sparsest quartile, Q4.*

## IV. Discussion and Conclusion

The forecast trace illustrates one series, the horizon chart summarizes errors, and subgroup charts show variation behind the average. LightGBM leads on average raw-unit errors and runtime, using a global model with known-future retail features.

Chronos ranks second in aggregate MAE/RMSE, wins most series by MAE at longer horizons, and has lower long-horizon MAE in Q4 despite no Favorita-specific fitting or covariates. This does not establish performance on other retailers.

ARIMA has the weakest raw-unit accuracy but the lowest MASE; small denominators in sparse series can amplify modest absolute errors.

Limitations are one retailer, seven selected families, historical validation, limited tuning, different model inputs, and unseeded Chronos sampling. Subgroup MAE is descriptive and scale-dependent.

Overall, LightGBM is preferable for raw-unit accuracy and runtime when retail features are known. Chronos is competitive on sparse, longer-horizon series; ARIMA is interpretable and has the lowest MASE. Future work could add uncertainty intervals and test another retailer.

## References

[1] A. F. Ansari *et al*., “Chronos: Learning the Language of Time Series,” *Transactions on Machine Learning Research*, 2024. [Online]. Available: <https://openreview.net/forum?id=gerNCVqqtR>

[2] R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. Melbourne, Australia: OTexts, 2021, sec. 5.8, “Evaluating point forecast accuracy.” [Online]. Available: <https://otexts.com/fpp3/accuracy.html>

[3] G. Ke *et al*., “LightGBM: A Highly Efficient Gradient Boosting Decision Tree,” in *Advances in Neural Information Processing Systems 30*, 2017. [Online]. Available: <https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html>

[4] Corporación Favorita, “Store Sales—Time Series Forecasting,” Kaggle competition dataset. [Online]. Available: <https://www.kaggle.com/competitions/store-sales-time-series-forecasting>

## Appendix A. Reproducibility and AI-use statement

The analysis code, notebooks, locked Python dependencies, saved forecasts, metric tables, and figures are provided with this project repository. The documented workflow builds the shared daily panel, runs the forecasting models, evaluates saved forecasts, and generates figures. Raw competition data are not versioned; the repository README documents the source and download procedure.

Generative AI assistance was used to support drafting and editing of project documentation and this manuscript. The author is responsible for reviewing all text, verifying every reported result against the saved metric tables and figures, checking cited sources, and ensuring that no generated claim exceeds the available evidence.
