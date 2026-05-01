from __future__ import annotations

from pathlib import Path

import pandas as pd


MOMENTUM_WINDOWS = (20, 60, 120)
VOLATILITY_WINDOWS = (20, 60)
SMA_WINDOWS = (20, 60)
BETA_WINDOW = 60

FACTOR_COLUMNS = [
    "return_1d",
    "momentum_20d",
    "momentum_60d",
    "momentum_120d",
    "reversal_5d",
    "volatility_20d",
    "volatility_60d",
    "volume_ratio_20d",
    "dollar_volume_20d",
    "price_to_sma_20",
    "price_to_sma_60",
    "market_beta_60d",
]


def build_factors(prices: pd.DataFrame, benchmark_ticker: str = "SPY") -> pd.DataFrame:
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    prices["volume_clean"] = prices["volume"].mask(prices["volume"].le(0))
    prices["dollar_volume"] = prices["adj_close"] * prices["volume_clean"]

    grouped = prices.groupby("ticker", group_keys=False)
    prices["return_1d"] = grouped["adj_close"].pct_change(fill_method=None)

    for window in MOMENTUM_WINDOWS:
        prices[f"momentum_{window}d"] = grouped["adj_close"].transform(
            lambda series, window=window: series / series.shift(window) - 1
        )

    prices["reversal_5d"] = -grouped["adj_close"].transform(lambda series: series / series.shift(5) - 1)

    for window in VOLATILITY_WINDOWS:
        prices[f"volatility_{window}d"] = grouped["return_1d"].transform(
            lambda series, window=window: series.rolling(window=window, min_periods=window).std()
        )

    average_volume_20d = grouped["volume_clean"].transform(
        lambda series: series.rolling(window=20, min_periods=20).mean()
    )
    prices["volume_ratio_20d"] = prices["volume_clean"] / average_volume_20d
    prices["dollar_volume_20d"] = grouped["dollar_volume"].transform(
        lambda series: series.rolling(window=20, min_periods=20).mean()
    )

    for window in SMA_WINDOWS:
        sma = grouped["adj_close"].transform(lambda series, window=window: series.rolling(window, min_periods=window).mean())
        prices[f"price_to_sma_{window}"] = prices["adj_close"] / sma

    prices["market_beta_60d"] = calculate_market_beta(
        prices=prices,
        benchmark_ticker=benchmark_ticker.upper(),
        window=BETA_WINDOW,
    )

    factors = prices.loc[:, ["date", "ticker", *FACTOR_COLUMNS]].copy()
    return factors.sort_values(["date", "ticker"]).reset_index(drop=True)


def calculate_market_beta(prices: pd.DataFrame, benchmark_ticker: str, window: int) -> pd.Series:
    benchmark = prices.loc[prices["ticker"].eq(benchmark_ticker), ["date", "return_1d"]]
    if benchmark.empty:
        return pd.Series(float("nan"), index=prices.index)

    benchmark = benchmark.rename(columns={"return_1d": "benchmark_return_1d"})
    beta_frame = prices.loc[:, ["date", "ticker", "return_1d"]].merge(benchmark, on="date", how="left")

    beta = pd.Series(float("nan"), index=beta_frame.index)
    for _, ticker_frame in beta_frame.groupby("ticker", sort=False):
        covariance = ticker_frame["return_1d"].rolling(window=window, min_periods=window).cov(
            ticker_frame["benchmark_return_1d"]
        )
        benchmark_variance = ticker_frame["benchmark_return_1d"].rolling(window=window, min_periods=window).var()
        beta.loc[ticker_frame.index] = covariance / benchmark_variance

    return beta


def save_factors(factors: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    factors.to_csv(output_path, index=False)
