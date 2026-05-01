from __future__ import annotations

from pathlib import Path

import pandas as pd

from qar.backtest import run_long_short_backtest, summarize_backtest
from qar.dataset import validate_columns
from qar.factors import FACTOR_COLUMNS
from qar.portfolio import build_long_short_weights


DEFAULT_EXPOSURE_COLUMNS = ["market_beta_60d", "volatility_60d", "momentum_120d", "dollar_volume_20d"]


def parse_float_list(raw_values: str) -> list[float]:
    values = [value.strip() for value in raw_values.split(",")]
    return [float(value) for value in values if value]


def run_factor_sweep(
    dataset: pd.DataFrame,
    target_column: str,
    factor_columns: list[str] | None = None,
    cost_bps_values: list[float] | None = None,
    long_count: int = 5,
    short_count: int = 5,
    rebalance_every: int = 5,
    start_date: str | None = None,
    end_date: str | None = None,
    exposure_columns: list[str] | None = None,
) -> pd.DataFrame:
    factor_columns = factor_columns or FACTOR_COLUMNS
    cost_bps_values = cost_bps_values or [0.0, 5.0, 10.0, 25.0]
    exposure_columns = exposure_columns or DEFAULT_EXPOSURE_COLUMNS
    validate_columns(dataset, ["date", "ticker", target_column, *factor_columns, *exposure_columns], Path("dataset"))

    dataset = filter_dataset_by_date(dataset, start_date=start_date, end_date=end_date)
    records = []

    for factor in factor_columns:
        for long_highest in [True, False]:
            weights = build_long_short_weights(
                dataset=dataset,
                factor_column=factor,
                long_count=long_count,
                short_count=short_count,
                rebalance_every=rebalance_every,
                long_highest=long_highest,
            )
            if weights.empty:
                continue

            exposure_summary = calculate_average_exposures(
                weights=weights,
                dataset=dataset,
                exposure_columns=exposure_columns,
            )
            direction = "long_high" if long_highest else "long_low"

            for cost_bps in cost_bps_values:
                backtest = run_long_short_backtest(
                    weights=weights,
                    dataset=dataset,
                    target_column=target_column,
                    cost_bps=cost_bps,
                )
                summary = summarize_backtest(backtest, periods_per_year=252 / rebalance_every)
                if summary.empty:
                    continue

                row = summary.iloc[0].to_dict()
                row.update(
                    {
                        "factor": factor,
                        "direction": direction,
                        "long_highest": long_highest,
                        "cost_bps": cost_bps,
                        "long_count": long_count,
                        "short_count": short_count,
                        "rebalance_every": rebalance_every,
                    }
                )
                row.update(exposure_summary)
                records.append(row)

    sweep = pd.DataFrame.from_records(records)
    if sweep.empty:
        return sweep

    first_columns = [
        "factor",
        "direction",
        "long_highest",
        "cost_bps",
        "periods",
        "start_date",
        "end_date",
        "net_sharpe",
        "net_annualized_return",
        "net_annualized_volatility",
        "max_drawdown",
        "win_rate",
        "average_turnover",
    ]
    remaining_columns = [column for column in sweep.columns if column not in first_columns]
    return sweep.loc[:, [*first_columns, *remaining_columns]].sort_values(
        ["cost_bps", "net_sharpe"],
        ascending=[True, False],
    )


def filter_dataset_by_date(dataset: pd.DataFrame, start_date: str | None, end_date: str | None) -> pd.DataFrame:
    filtered = dataset.copy()
    if start_date:
        filtered = filtered.loc[filtered["date"].ge(pd.Timestamp(start_date))]
    if end_date:
        filtered = filtered.loc[filtered["date"].le(pd.Timestamp(end_date))]
    return filtered.reset_index(drop=True)


def calculate_average_exposures(
    weights: pd.DataFrame,
    dataset: pd.DataFrame,
    exposure_columns: list[str],
) -> dict[str, float]:
    exposures = weights.merge(
        dataset.loc[:, ["date", "ticker", *exposure_columns]],
        on=["date", "ticker"],
        how="left",
        validate="one_to_one",
    )

    summary = {}
    for column in exposure_columns:
        daily_exposure = (exposures["weight"] * exposures[column]).groupby(exposures["date"]).sum()
        summary[f"average_{column}_exposure"] = daily_exposure.mean()
    return summary


def save_factor_sweep(sweep: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(output_path, index=False)
