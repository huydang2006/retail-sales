"""Create result figures from saved evaluation tables and forecasts."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_prep import SERIES_KEYS
from src.evaluate import METRICS_DIR, load_evaluated_forecasts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def _read_metrics(filename: str) -> pd.DataFrame:
    path = METRICS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"metric table is missing: {path}; run src.evaluate first")
    return pd.read_csv(path)


def plot_model_horizons(metrics: pd.DataFrame) -> plt.Figure:
    """Plot MAE, RMSE and MASE by model and forecast horizon."""
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for axis, metric in zip(axes, ("mae", "rmse", "mase")):
        pivoted = metrics.pivot(index="horizon_days", columns="model", values=metric)
        pivoted.plot(kind="bar", ax=axis, rot=0)
        axis.set_title(metric.upper())
        axis.set_xlabel("Forecast horizon (days)")
        axis.set_ylabel(metric.upper())
        axis.legend(title="Model")
    return figure


def plot_subgroup(metrics: pd.DataFrame, subgroup: str) -> plt.Figure:
    """Plot grouped MAE across nested forecast horizons."""
    subset = metrics.loc[metrics["subgroup"].eq(subgroup)]
    group_order = {
        "holiday": ("false", "true"),
        "promotion": ("not_promoted", "promoted"),
        "sparsity_quartile": ("q1", "q2", "q3", "q4"),
    }
    group_labels = {
        "false": "No holiday",
        "true": "Holiday",
        "not_promoted": "Not promoted",
        "promoted": "Promoted",
        "q1": "Q1",
        "q2": "Q2",
        "q3": "Q3",
        "q4": "Q4",
    }
    present_groups = set(subset["group"])
    groups = [group for group in group_order[subgroup] if group in present_groups]
    columns = min(2, len(groups))
    rows = (len(groups) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(10, 3.5 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    for axis, group in zip(axes.flat, groups):
        group_values = subset.loc[subset["group"].eq(group)]
        for model, values in group_values.groupby("model", observed=True):
            values = values.sort_values("horizon_days")
            axis.plot(values["horizon_days"], values["mae"], marker="o", label=model)
        count = int(
            group_values.loc[group_values["horizon_days"].eq(28), "observation_count"].iloc[0]
        )
        axis.set_title(f"{group_labels[group]} (28-day n={count:,})")
        axis.set_xticks((7, 14, 28))
        axis.set_xlabel("Forecast horizon (days)")
        axis.set_ylabel("MAE")
        axis.legend(title="Model", fontsize="small")
    for axis in axes.flat[len(groups) :]:
        axis.set_visible(False)
    figure.suptitle(f"{subgroup.replace('_', ' ').title()} comparison")
    return figure


def plot_representative_trace(evaluated: pd.DataFrame) -> plt.Figure:
    """Plot the highest-sales 28-day validation trace at the first origin."""
    first_origin = evaluated["origin"].min()
    window = evaluated.loc[evaluated["origin"].eq(first_origin)]
    totals = window.groupby(SERIES_KEYS, observed=True)["sales"].sum()
    store_nbr, family = totals.idxmax()
    selected = window.loc[
        window["store_nbr"].eq(store_nbr) & window["family"].eq(family)
    ].sort_values("date")

    figure, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    actual = selected.drop_duplicates("date")
    axis.plot(actual["date"], actual["sales"], color="black", linewidth=2, label="Actual")
    for model, values in selected.groupby("model", observed=True):
        axis.plot(values["date"], values["forecast"], marker="o", label=model)
    axis.set_title(f"Representative forecast: store {store_nbr}, {family}")
    axis.set_xlabel("Date")
    axis.set_ylabel("Daily sales")
    axis.legend()
    figure.autofmt_xdate()
    return figure


def create_result_figures() -> list[Path]:
    """Create figures and return repository-relative output paths."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    subgroup_metrics = _read_metrics("subgroup_metrics.csv")
    figures = {
        "model_horizon_comparison.png": plot_model_horizons(
            _read_metrics("model_horizon_metrics.csv")
        ),
        "holiday_mae_comparison.png": plot_subgroup(subgroup_metrics, "holiday"),
        "promotion_mae_comparison.png": plot_subgroup(subgroup_metrics, "promotion"),
        "sparsity_mae_comparison.png": plot_subgroup(subgroup_metrics, "sparsity_quartile"),
        "representative_forecast_trace.png": plot_representative_trace(
            load_evaluated_forecasts()
        ),
    }
    paths = []
    for filename, figure in figures.items():
        relative_path = Path("results") / "figures" / filename
        figure.savefig(PROJECT_ROOT / relative_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        paths.append(relative_path)
    return paths


def main() -> None:
    """Create figures from saved forecasts and previously computed metrics."""
    paths = create_result_figures()
    print(f"Wrote {len(paths)} figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
