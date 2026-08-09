from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from qar.data import download_prices
from qar.dataset import build_model_dataset
from qar.factors import build_factors
from qar.targets import build_targets


CONSTITUENTS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
BENCHMARK = "SPY"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a survivorship-biased research dataset from current S&P 500 constituents."
    )
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-wait", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path, default=Path("data/sp500_current"))
    parser.add_argument("--constituents-only", action="store_true")
    return parser.parse_args()


def yahoo_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace(".", "-")


def fetch_current_constituents(url: str = CONSTITUENTS_URL) -> pd.DataFrame:
    response = requests.get(
        url,
        headers={"User-Agent": "QAR research pipeline (educational use)"},
        timeout=30,
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    table = soup.find("table", id="constituents")
    if table is None:
        raise RuntimeError("Could not find the S&P 500 constituents table.")

    headers = [cell.get_text(" ", strip=True) for cell in table.find_all("th")]
    headers = headers[:8]
    records = []
    for row in table.find_all("tr")[1:]:
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all("td")]
        if len(cells) < len(headers):
            continue
        records.append(dict(zip(headers, cells[: len(headers)])))
    constituents = pd.DataFrame.from_records(records)
    if constituents.empty or "Symbol" not in constituents.columns:
        raise RuntimeError("The constituents table was empty or had an unexpected schema.")

    constituents = constituents.rename(
        columns={
            "Symbol": "source_symbol",
            "Security": "security",
            "GICS Sector": "gics_sector",
            "GICS Sub-Industry": "gics_sub_industry",
            "Headquarters Location": "headquarters",
            "Date added": "date_added",
            "CIK": "cik",
            "Founded": "founded",
        }
    )
    constituents["ticker"] = constituents["source_symbol"].map(yahoo_symbol)
    constituents["date_added"] = pd.to_datetime(constituents["date_added"], errors="coerce")
    constituents["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    constituents["source_url"] = url
    constituents["point_in_time_membership"] = False
    constituents["survivorship_bias_warning"] = (
        "Current constituents projected backward; not suitable for unbiased historical performance claims."
    )
    if constituents["ticker"].duplicated().any():
        duplicates = constituents.loc[constituents["ticker"].duplicated(False), "ticker"].tolist()
        raise RuntimeError(f"Duplicate normalized ticker symbols: {duplicates}")
    return constituents.sort_values("ticker").reset_index(drop=True)


def ticker_batches(tickers: list[str], batch_size: int) -> list[list[str]]:
    if batch_size <= 0:
        raise ValueError("batch-size must be positive.")
    return [tickers[start : start + batch_size] for start in range(0, len(tickers), batch_size)]


def download_batch_with_retries(
    tickers: list[str],
    start: str,
    end: str | None,
    retries: int,
    retry_wait: float,
) -> pd.DataFrame:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return download_prices(tickers=tickers, start=start, end=end)
        except Exception as error:  # network/provider errors vary by yfinance release
            last_error = error
            if attempt < retries:
                time.sleep(retry_wait * attempt)
    raise RuntimeError(f"Batch failed after {retries} attempts: {tickers}") from last_error


def download_universe_prices(
    tickers: list[str],
    start: str,
    end: str | None,
    batch_size: int,
    retries: int,
    retry_wait: float,
) -> pd.DataFrame:
    batches = ticker_batches(tickers, batch_size)
    frames = []
    for batch_number, batch in enumerate(batches, start=1):
        print(f"Downloading batch {batch_number}/{len(batches)} ({len(batch)} tickers)...", flush=True)
        frame = download_batch_with_retries(batch, start, end, retries, retry_wait)
        frames.append(frame)
        print(
            f"  received {len(frame):,} rows for {frame['ticker'].nunique()} tickers",
            flush=True,
        )
    prices = pd.concat(frames, ignore_index=True)
    if prices.duplicated(["date", "ticker"]).any():
        raise RuntimeError("Downloaded prices contain duplicate date/ticker rows.")
    return prices.sort_values(["ticker", "date"]).reset_index(drop=True)


def build_coverage(
    constituents: pd.DataFrame,
    prices: pd.DataFrame,
    requested_tickers: list[str],
) -> pd.DataFrame:
    coverage = (
        prices.groupby("ticker")
        .agg(
            first_date=("date", "min"),
            last_date=("date", "max"),
            rows=("date", "size"),
            missing_volume=("volume", lambda values: int(values.isna().sum())),
            nonpositive_volume=("volume", lambda values: int(values.fillna(0).le(0).sum())),
        )
        .reset_index()
    )
    requested = pd.DataFrame({"ticker": requested_tickers})
    coverage = requested.merge(coverage, on="ticker", how="left")
    metadata = constituents.loc[:, ["ticker", "security", "gics_sector", "date_added"]]
    coverage = coverage.merge(metadata, on="ticker", how="left")
    coverage["is_benchmark"] = coverage["ticker"].eq(BENCHMARK)
    coverage["download_succeeded"] = coverage["rows"].fillna(0).gt(0)
    return coverage.sort_values(["download_succeeded", "ticker"], ascending=[True, True])


def write_readme(output_dir: Path, constituents: pd.DataFrame, coverage: pd.DataFrame) -> None:
    failed = coverage.loc[~coverage["download_succeeded"], "ticker"].tolist()
    lines = [
        "# Current S&P 500 Research Dataset",
        "",
        f"Constituent snapshot retrieved: {constituents['retrieved_at_utc'].iloc[0]}",
        f"Source: {CONSTITUENTS_URL}",
        f"Current constituent securities: {len(constituents):,}",
        f"Successfully downloaded stock tickers: {coverage.loc[~coverage['is_benchmark'], 'download_succeeded'].sum():,}",
        f"Failed symbols: {', '.join(failed) if failed else 'none'}",
        "",
        "## Important limitation",
        "",
        "This first-stage dataset projects current index constituents backward through history.",
        "It therefore has survivorship and membership lookahead bias and must not be used for",
        "unbiased historical performance claims. It is intended to validate the larger-universe",
        "ML pipeline before point-in-time membership and removed constituents are added.",
        "",
        "SPY is present in prices and factors only as the market-beta benchmark. It is excluded",
        "from the modeling dataset.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    constituents = fetch_current_constituents()
    constituents_path = args.output_dir / "constituents.csv"
    constituents.to_csv(constituents_path, index=False)
    print(f"Saved {len(constituents):,} current constituent securities to {constituents_path}")
    if args.constituents_only:
        return

    stock_tickers = constituents["ticker"].tolist()
    requested_tickers = [*stock_tickers, BENCHMARK]
    prices = download_universe_prices(
        requested_tickers,
        start=args.start,
        end=args.end,
        batch_size=args.batch_size,
        retries=args.retries,
        retry_wait=args.retry_wait,
    )
    coverage = build_coverage(constituents, prices, requested_tickers)
    prices_path = args.output_dir / "prices.csv.gz"
    coverage_path = args.output_dir / "coverage.csv"
    prices.to_csv(prices_path, index=False, compression="gzip")
    coverage.to_csv(coverage_path, index=False)
    print(f"Saved {len(prices):,} price rows for {prices['ticker'].nunique()} tickers")

    print("Building factors...", flush=True)
    factors = build_factors(prices, benchmark_ticker=BENCHMARK)
    factors_path = args.output_dir / "factors.csv.gz"
    factors.to_csv(factors_path, index=False, compression="gzip")

    print("Building targets...", flush=True)
    targets = build_targets(prices)
    targets_path = args.output_dir / "targets.csv.gz"
    targets.to_csv(targets_path, index=False, compression="gzip")

    print("Building 20-day modeling dataset...", flush=True)
    dataset = build_model_dataset(
        factors=factors,
        targets=targets,
        target_column="forward_return_20d",
        exclude_tickers=[BENCHMARK],
    )
    dataset = dataset.merge(
        constituents.loc[:, ["ticker", "security", "gics_sector", "gics_sub_industry"]],
        on="ticker",
        how="left",
        validate="many_to_one",
    )
    dataset_path = args.output_dir / "model_dataset_20d.csv.gz"
    dataset.to_csv(dataset_path, index=False, compression="gzip")
    write_readme(args.output_dir, constituents, coverage)

    daily_assets = dataset.groupby("date")["ticker"].nunique()
    print("\nDataset summary")
    print(f"Rows: {len(dataset):,}")
    print(f"Stocks: {dataset['ticker'].nunique():,}")
    print(f"Dates: {dataset['date'].nunique():,}")
    print(f"Date range: {dataset['date'].min().date()} to {dataset['date'].max().date()}")
    print(f"Median stocks per date: {daily_assets.median():,.0f}")
    print(f"Minimum stocks per date: {daily_assets.min():,.0f}")
    print(f"Maximum stocks per date: {daily_assets.max():,.0f}")
    print(f"Saved outputs under {args.output_dir}")


if __name__ == "__main__":
    main()
