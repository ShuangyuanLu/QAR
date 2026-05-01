from __future__ import annotations

from pathlib import Path

import pandas as pd

from qar.dataset import validate_columns
from qar.factors import FACTOR_COLUMNS


def load_model_dataset(input_path: Path, target_column: str) -> pd.DataFrame:
    dataset = pd.read_csv(input_path, parse_dates=["date"])
    validate_columns(dataset, ["date", "ticker", *FACTOR_COLUMNS, target_column], input_path)
    dataset["ticker"] = dataset["ticker"].astype(str).str.upper()
    return dataset.sort_values(["date", "ticker"]).reset_index(drop=True)


def build_factor_diagnostics(
    dataset: pd.DataFrame,
    target_column: str,
    factor_columns: list[str] | None = None,
    min_assets: int = 5,
) -> pd.DataFrame:
    factor_columns = factor_columns or FACTOR_COLUMNS
    daily_ic = calculate_daily_rank_ic(
        dataset=dataset,
        target_column=target_column,
        factor_columns=factor_columns,
        min_assets=min_assets,
    )
    return summarize_daily_rank_ic(daily_ic)


def calculate_daily_rank_ic(
    dataset: pd.DataFrame,
    target_column: str,
    factor_columns: list[str],
    min_assets: int,
) -> pd.DataFrame:
    records = []

    for factor in factor_columns:
        values = dataset.loc[:, ["date", factor, target_column]].dropna()
        for date, date_values in values.groupby("date", sort=True):
            if len(date_values) < min_assets:
                continue
            if date_values[factor].nunique() < 2 or date_values[target_column].nunique() < 2:
                continue

            rank_ic = date_values[factor].corr(date_values[target_column], method="spearman")
            if pd.isna(rank_ic):
                continue

            records.append(
                {
                    "date": date,
                    "factor": factor,
                    "rank_ic": rank_ic,
                    "assets": len(date_values),
                }
            )

    return pd.DataFrame.from_records(records, columns=["date", "factor", "rank_ic", "assets"])


def summarize_daily_rank_ic(daily_ic: pd.DataFrame) -> pd.DataFrame:
    if daily_ic.empty:
        return pd.DataFrame(
            columns=[
                "factor",
                "mean_ic",
                "median_ic",
                "std_ic",
                "t_stat",
                "positive_rate",
                "observations",
                "average_assets",
            ]
        )

    summary = (
        daily_ic.groupby("factor")
        .agg(
            mean_ic=("rank_ic", "mean"),
            median_ic=("rank_ic", "median"),
            std_ic=("rank_ic", "std"),
            positive_rate=("rank_ic", lambda series: series.gt(0).mean()),
            observations=("rank_ic", "count"),
            average_assets=("assets", "mean"),
        )
        .reset_index()
    )
    standard_error = summary["std_ic"] / summary["observations"].pow(0.5)
    summary["t_stat"] = summary["mean_ic"] / standard_error
    summary = summary[
        ["factor", "mean_ic", "median_ic", "std_ic", "t_stat", "positive_rate", "observations", "average_assets"]
    ]
    return summary.sort_values("mean_ic", ascending=False).reset_index(drop=True)


def build_ic_by_year(daily_ic: pd.DataFrame) -> pd.DataFrame:
    if daily_ic.empty:
        return pd.DataFrame(
            columns=[
                "factor",
                "year",
                "mean_ic",
                "median_ic",
                "std_ic",
                "t_stat",
                "positive_rate",
                "observations",
                "average_assets",
            ]
        )

    yearly_ic = daily_ic.copy()
    yearly_ic["year"] = yearly_ic["date"].dt.year
    summary = (
        yearly_ic.groupby(["factor", "year"])
        .agg(
            mean_ic=("rank_ic", "mean"),
            median_ic=("rank_ic", "median"),
            std_ic=("rank_ic", "std"),
            positive_rate=("rank_ic", lambda series: series.gt(0).mean()),
            observations=("rank_ic", "count"),
            average_assets=("assets", "mean"),
        )
        .reset_index()
    )
    standard_error = summary["std_ic"] / summary["observations"].pow(0.5)
    summary["t_stat"] = summary["mean_ic"] / standard_error
    return summary[
        ["factor", "year", "mean_ic", "median_ic", "std_ic", "t_stat", "positive_rate", "observations", "average_assets"]
    ].sort_values(["factor", "year"]).reset_index(drop=True)


def build_rolling_ic(daily_ic: pd.DataFrame, window: int = 252, min_periods: int = 60) -> pd.DataFrame:
    if daily_ic.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "factor",
                "rolling_mean_ic",
                "rolling_std_ic",
                "rolling_positive_rate",
                "observations",
            ]
        )

    frames = []
    for factor, factor_ic in daily_ic.groupby("factor", sort=True):
        factor_ic = factor_ic.sort_values("date").copy()
        rolling_rank_ic = factor_ic["rank_ic"].rolling(window=window, min_periods=min_periods)
        factor_ic["rolling_mean_ic"] = rolling_rank_ic.mean()
        factor_ic["rolling_std_ic"] = rolling_rank_ic.std()
        factor_ic["rolling_positive_rate"] = (
            factor_ic["rank_ic"].gt(0).astype(float).rolling(window=window, min_periods=min_periods).mean()
        )
        factor_ic["observations"] = rolling_rank_ic.count()
        factor_ic = factor_ic.dropna(subset=["rolling_mean_ic"])
        frames.append(
            factor_ic.loc[
                :, ["date", "factor", "rolling_mean_ic", "rolling_std_ic", "rolling_positive_rate", "observations"]
            ]
        )

    if not frames:
        return pd.DataFrame(
            columns=[
                "date",
                "factor",
                "rolling_mean_ic",
                "rolling_std_ic",
                "rolling_positive_rate",
                "observations",
            ]
        )
    return pd.concat(frames, ignore_index=True).sort_values(["date", "factor"]).reset_index(drop=True)


def build_factor_correlation_matrix(
    dataset: pd.DataFrame,
    factor_columns: list[str] | None = None,
    min_assets: int = 5,
) -> pd.DataFrame:
    factor_columns = factor_columns or FACTOR_COLUMNS
    correlation_sum = pd.DataFrame(0.0, index=factor_columns, columns=factor_columns)
    correlation_count = pd.DataFrame(0, index=factor_columns, columns=factor_columns)

    for _, date_values in dataset.groupby("date", sort=True):
        if len(date_values) < min_assets:
            continue

        correlations = date_values.loc[:, factor_columns].corr(method="spearman")
        valid = correlations.notna()
        correlation_sum = correlation_sum.add(correlations.fillna(0.0), fill_value=0.0)
        correlation_count = correlation_count.add(valid.astype(int), fill_value=0)

    average_correlation = correlation_sum / correlation_count.replace(0, pd.NA)
    average_correlation.index.name = "factor"
    return average_correlation


def build_quantile_returns(
    dataset: pd.DataFrame,
    target_column: str,
    factor_columns: list[str] | None = None,
    quantiles: int = 5,
    min_assets: int = 5,
) -> pd.DataFrame:
    daily_quantile_returns = calculate_daily_quantile_returns(
        dataset=dataset,
        target_column=target_column,
        factor_columns=factor_columns or FACTOR_COLUMNS,
        quantiles=quantiles,
        min_assets=min_assets,
    )
    return summarize_quantile_returns(daily_quantile_returns, quantiles=quantiles)


def calculate_daily_quantile_returns(
    dataset: pd.DataFrame,
    target_column: str,
    factor_columns: list[str],
    quantiles: int,
    min_assets: int,
) -> pd.DataFrame:
    records = []
    minimum_assets = max(min_assets, quantiles)

    for factor in factor_columns:
        values = dataset.loc[:, ["date", factor, target_column]].dropna()
        for date, date_values in values.groupby("date", sort=True):
            if len(date_values) < minimum_assets or date_values[factor].nunique() < 2:
                continue

            ranked_values = date_values.copy()
            ranked_values["bucket"] = pd.qcut(
                ranked_values[factor].rank(method="first"),
                q=quantiles,
                labels=[f"Q{quantile}" for quantile in range(1, quantiles + 1)],
            )
            bucket_returns = (
                ranked_values.groupby("bucket", observed=True)[target_column]
                .agg(forward_return="mean", assets="count")
                .reset_index()
            )
            if len(bucket_returns) < quantiles:
                continue

            for _, row in bucket_returns.iterrows():
                records.append(
                    {
                        "date": date,
                        "factor": factor,
                        "bucket": row["bucket"],
                        "forward_return": row["forward_return"],
                        "assets": row["assets"],
                    }
                )

            bottom_return = bucket_returns.loc[bucket_returns["bucket"].eq("Q1"), "forward_return"].iloc[0]
            top_return = bucket_returns.loc[bucket_returns["bucket"].eq(f"Q{quantiles}"), "forward_return"].iloc[0]
            bottom_assets = bucket_returns.loc[bucket_returns["bucket"].eq("Q1"), "assets"].iloc[0]
            top_assets = bucket_returns.loc[bucket_returns["bucket"].eq(f"Q{quantiles}"), "assets"].iloc[0]
            records.append(
                {
                    "date": date,
                    "factor": factor,
                    "bucket": f"Q{quantiles}-Q1",
                    "forward_return": top_return - bottom_return,
                    "assets": top_assets + bottom_assets,
                }
            )

    return pd.DataFrame.from_records(records, columns=["date", "factor", "bucket", "forward_return", "assets"])


def summarize_quantile_returns(daily_quantile_returns: pd.DataFrame, quantiles: int) -> pd.DataFrame:
    if daily_quantile_returns.empty:
        return pd.DataFrame(
            columns=[
                "factor",
                "bucket",
                "mean_forward_return",
                "median_forward_return",
                "std_forward_return",
                "t_stat",
                "positive_rate",
                "observations",
                "average_assets",
            ]
        )

    summary = (
        daily_quantile_returns.groupby(["factor", "bucket"])
        .agg(
            mean_forward_return=("forward_return", "mean"),
            median_forward_return=("forward_return", "median"),
            std_forward_return=("forward_return", "std"),
            positive_rate=("forward_return", lambda series: series.gt(0).mean()),
            observations=("forward_return", "count"),
            average_assets=("assets", "mean"),
        )
        .reset_index()
    )
    standard_error = summary["std_forward_return"] / summary["observations"].pow(0.5)
    summary["t_stat"] = summary["mean_forward_return"] / standard_error
    summary["bucket_order"] = summary["bucket"].map(
        {**{f"Q{quantile}": quantile for quantile in range(1, quantiles + 1)}, f"Q{quantiles}-Q1": quantiles + 1}
    )
    summary = summary.sort_values(["factor", "bucket_order"]).drop(columns=["bucket_order"])
    return summary[
        [
            "factor",
            "bucket",
            "mean_forward_return",
            "median_forward_return",
            "std_forward_return",
            "t_stat",
            "positive_rate",
            "observations",
            "average_assets",
        ]
    ].reset_index(drop=True)


def save_report(report: pd.DataFrame, output_path: Path, include_index: bool = False) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=include_index)


def save_factor_diagnostics(diagnostics: pd.DataFrame, output_path: Path) -> None:
    save_report(diagnostics, output_path)
