from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from qar.diagnostics import calculate_daily_rank_ic, summarize_daily_rank_ic
from qar.factors import FACTOR_COLUMNS
from qar.portfolio import build_long_short_weights_for_dates


def run_walk_forward_factor_selection(
    dataset: pd.DataFrame,
    target_column: str,
    first_test_year: int,
    long_count: int,
    short_count: int,
    rebalance_every: int,
    target_horizon: int,
    factor_columns: list[str] | None = None,
    selection_metric: str = "abs_mean_ic",
    min_assets: int = 5,
    min_ic_observations: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    factor_columns = factor_columns or FACTOR_COLUMNS
    dataset = dataset.sort_values(["date", "ticker"]).reset_index(drop=True)

    selections = build_factor_selections(
        dataset=dataset,
        target_column=target_column,
        first_test_year=first_test_year,
        target_horizon=target_horizon,
        factor_columns=factor_columns,
        selection_metric=selection_metric,
        min_assets=min_assets,
        min_ic_observations=min_ic_observations,
    )
    weights = build_walk_forward_weights(
        dataset=dataset,
        selections=selections,
        first_test_year=first_test_year,
        long_count=long_count,
        short_count=short_count,
        rebalance_every=rebalance_every,
    )
    return weights, selections


def build_factor_selections(
    dataset: pd.DataFrame,
    target_column: str,
    first_test_year: int,
    target_horizon: int,
    factor_columns: list[str],
    selection_metric: str,
    min_assets: int,
    min_ic_observations: int,
) -> pd.DataFrame:
    records = []
    years = sorted(year for year in dataset["date"].dt.year.unique() if year >= first_test_year)

    for year in years:
        test_dates = dataset.loc[dataset["date"].dt.year.eq(year), "date"].drop_duplicates().sort_values()
        if test_dates.empty:
            continue

        first_test_date = test_dates.iloc[0]
        training = build_purged_training_dataset(
            dataset=dataset,
            first_test_date=first_test_date,
            target_horizon=target_horizon,
        )
        if training.empty:
            continue

        daily_ic = calculate_daily_rank_ic(
            dataset=training,
            target_column=target_column,
            factor_columns=factor_columns,
            min_assets=min_assets,
        )
        summary = summarize_daily_rank_ic(daily_ic)
        summary = summary.loc[summary["observations"].ge(min_ic_observations)].copy()
        if summary.empty:
            continue

        summary["selection_score"] = calculate_selection_score(summary, selection_metric=selection_metric)
        summary = summary.dropna(subset=["selection_score"])
        if summary.empty:
            continue

        selected = summary.sort_values(["selection_score", "mean_ic"], ascending=[False, False]).iloc[0]
        records.append(
            {
                "test_year": year,
                "selected_factor": selected["factor"],
                "long_highest": bool(selected["mean_ic"] >= 0),
                "selection_metric": selection_metric,
                "selection_score": selected["selection_score"],
                "mean_ic": selected["mean_ic"],
                "median_ic": selected["median_ic"],
                "std_ic": selected["std_ic"],
                "t_stat": selected["t_stat"],
                "positive_rate": selected["positive_rate"],
                "observations": selected["observations"],
                "average_assets": selected["average_assets"],
                "training_start": training["date"].min(),
                "training_end": training["date"].max(),
                "test_start": test_dates.min(),
                "test_end": test_dates.max(),
            }
        )

    selections = pd.DataFrame.from_records(records)
    if selections.empty:
        raise RuntimeError("No walk-forward factor selections were produced. Check first test year and minimum history.")
    return selections.sort_values("test_year").reset_index(drop=True)


def build_purged_training_dataset(
    dataset: pd.DataFrame,
    first_test_date: pd.Timestamp,
    target_horizon: int,
) -> pd.DataFrame:
    training_dates = dataset.loc[dataset["date"].lt(first_test_date), "date"].drop_duplicates().sort_values()
    if target_horizon > 0:
        training_dates = training_dates.iloc[:-target_horizon]
    if training_dates.empty:
        return dataset.iloc[0:0].copy()

    last_training_date = training_dates.iloc[-1]
    return dataset.loc[dataset["date"].le(last_training_date)].copy()


def calculate_selection_score(summary: pd.DataFrame, selection_metric: str) -> pd.Series:
    if selection_metric == "abs_mean_ic":
        return summary["mean_ic"].abs()
    if selection_metric == "mean_ic":
        return summary["mean_ic"]
    if selection_metric == "abs_t_stat":
        return summary["t_stat"].abs()
    raise ValueError("selection_metric must be one of: abs_mean_ic, mean_ic, abs_t_stat.")


def build_walk_forward_weights(
    dataset: pd.DataFrame,
    selections: pd.DataFrame,
    first_test_year: int,
    long_count: int,
    short_count: int,
    rebalance_every: int,
) -> pd.DataFrame:
    out_of_sample = dataset.loc[dataset["date"].dt.year.ge(first_test_year)].copy()
    rebalance_dates = out_of_sample["date"].drop_duplicates().sort_values().iloc[::rebalance_every]
    selection_by_year = selections.set_index("test_year")

    frames = []
    rebalance_number = 0
    for date in rebalance_dates:
        year = date.year
        if year not in selection_by_year.index:
            continue

        selection = selection_by_year.loc[year]
        weights = build_long_short_weights_for_dates(
            dataset=out_of_sample,
            factor_column=selection["selected_factor"],
            long_count=long_count,
            short_count=short_count,
            rebalance_dates=[date],
            long_highest=bool(selection["long_highest"]),
            rebalance_number_start=rebalance_number,
            extra_columns={
                "test_year": year,
                "selection_metric": selection["selection_metric"],
                "selection_score": selection["selection_score"],
                "selection_mean_ic": selection["mean_ic"],
                "selection_t_stat": selection["t_stat"],
                "long_highest": bool(selection["long_highest"]),
            },
        )
        if weights.empty:
            continue

        frames.append(weights)
        rebalance_number += 1

    if not frames:
        raise RuntimeError("No walk-forward weights were produced.")

    return pd.concat(frames, ignore_index=True).sort_values(["date", "side", "rank", "ticker"]).reset_index(drop=True)


def infer_target_horizon(target_column: str) -> int:
    match = re.search(r"_(\d+)d$", target_column)
    if not match:
        raise ValueError(f"Could not infer target horizon from target column: {target_column}")
    return int(match.group(1))


def save_walk_forward_selections(selections: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selections.to_csv(output_path, index=False)
