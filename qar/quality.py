from __future__ import annotations

from pathlib import Path

import pandas as pd

from qar.config import PRICE_COLUMNS, REQUIRED_PRICE_COLUMNS


def build_data_quality_report(prices: pd.DataFrame, input_path: Path) -> str:
    daily_returns = prices.groupby("ticker", group_keys=False)["adj_close"].pct_change()
    duplicate_rows = prices.duplicated(subset=["date", "ticker"], keep=False)
    invalid_price_rows = prices[PRICE_COLUMNS].le(0).any(axis=1)
    zero_volume_rows = prices["volume"].fillna(0).le(0)

    report_lines = [
        "Data Quality Report",
        f"Input: {input_path}",
        "",
        "Summary",
        f"Rows: {len(prices):,}",
        f"Tickers: {prices['ticker'].nunique():,}",
        f"Date range: {prices['date'].min().date()} to {prices['date'].max().date()}",
        "",
        "Issues",
        f"Duplicate date/ticker rows: {int(duplicate_rows.sum()):,}",
        f"Rows with missing adj_close: {int(prices['adj_close'].isna().sum()):,}",
        f"Rows with missing volume: {int(prices['volume'].isna().sum()):,}",
        f"Rows with zero or negative volume: {int(zero_volume_rows.sum()):,}",
        f"Rows with zero or negative prices: {int(invalid_price_rows.sum()):,}",
        f"Rows with daily returns above 25% in absolute value: {int(daily_returns.abs().gt(0.25).sum()):,}",
        "",
        "Missing Values by Column",
        prices[REQUIRED_PRICE_COLUMNS].isna().sum().to_string(),
        "",
        "Ticker Coverage",
        build_ticker_coverage(prices).to_string(index=False),
        "",
        "Largest Absolute Daily Returns",
        build_largest_return_moves(prices, daily_returns).to_string(index=False),
    ]

    return "\n".join(report_lines)


def build_ticker_coverage(prices: pd.DataFrame) -> pd.DataFrame:
    coverage = (
        prices.groupby("ticker")
        .agg(
            first_date=("date", "min"),
            last_date=("date", "max"),
            rows=("date", "size"),
            missing_adj_close=("adj_close", lambda series: int(series.isna().sum())),
            zero_or_negative_volume=("volume", lambda series: int(series.fillna(0).le(0).sum())),
        )
        .reset_index()
        .sort_values(["first_date", "ticker"])
    )
    coverage["first_date"] = coverage["first_date"].dt.date
    coverage["last_date"] = coverage["last_date"].dt.date
    return coverage


def build_largest_return_moves(prices: pd.DataFrame, daily_returns: pd.Series, limit: int = 10) -> pd.DataFrame:
    moves = prices.loc[:, ["date", "ticker", "adj_close"]].copy()
    moves["return_1d"] = daily_returns
    moves = moves.dropna(subset=["return_1d"])
    moves["abs_return_1d"] = moves["return_1d"].abs()
    moves = moves.nlargest(limit, "abs_return_1d")
    moves["date"] = moves["date"].dt.date
    moves["return_1d"] = moves["return_1d"].map("{:.2%}".format)
    moves["abs_return_1d"] = moves["abs_return_1d"].map("{:.2%}".format)
    return moves[["date", "ticker", "adj_close", "return_1d", "abs_return_1d"]]
