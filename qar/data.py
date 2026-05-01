from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from qar.config import REQUIRED_PRICE_COLUMNS


def parse_tickers(raw_tickers: str) -> list[str]:
    tickers = [ticker.strip().upper() for ticker in raw_tickers.split(",")]
    return [ticker for ticker in tickers if ticker]


def download_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    if not tickers:
        raise ValueError("At least one ticker is required.")

    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,
        actions=False,
        group_by="ticker",
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise RuntimeError("No price data was returned. Check tickers, dates, and network access.")

    prices = normalize_yfinance_frame(raw, tickers)
    prices = prices.dropna(subset=["adj_close"]).sort_values(["date", "ticker"])
    return prices.reset_index(drop=True)


def normalize_yfinance_frame(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        frames = []
        for ticker in tickers:
            if ticker not in raw.columns.get_level_values(0):
                continue
            frame = raw[ticker].copy()
            frame["ticker"] = ticker
            frames.append(frame)

        if not frames:
            raise RuntimeError("Downloaded data did not contain any requested tickers.")

        prices = pd.concat(frames)
    else:
        prices = raw.copy()
        prices["ticker"] = tickers[0]

    prices.index.name = "date"
    prices = prices.reset_index()
    prices.columns = [standardize_column_name(column) for column in prices.columns]
    return prices


def standardize_column_name(column: str) -> str:
    return str(column).strip().lower().replace(" ", "_")


def save_prices(prices: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(output_path, index=False)


def load_prices(input_path: Path) -> pd.DataFrame:
    prices = pd.read_csv(input_path, parse_dates=["date"])
    missing_columns = [column for column in REQUIRED_PRICE_COLUMNS if column not in prices.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"{input_path} is missing required columns: {missing}")

    prices["ticker"] = prices["ticker"].astype(str).str.upper()
    return prices.sort_values(["ticker", "date"]).reset_index(drop=True)
