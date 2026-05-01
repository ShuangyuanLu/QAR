from __future__ import annotations

from pathlib import Path

import pandas as pd

from qar.factors import FACTOR_COLUMNS


def load_factors(input_path: Path) -> pd.DataFrame:
    factors = pd.read_csv(input_path, parse_dates=["date"])
    validate_columns(factors, ["date", "ticker", *FACTOR_COLUMNS], input_path)
    factors["ticker"] = factors["ticker"].astype(str).str.upper()
    return factors.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_targets(input_path: Path, target_column: str) -> pd.DataFrame:
    targets = pd.read_csv(input_path, parse_dates=["date"])
    validate_columns(targets, ["date", "ticker", target_column], input_path)
    targets["ticker"] = targets["ticker"].astype(str).str.upper()
    return targets.sort_values(["ticker", "date"]).reset_index(drop=True)


def build_model_dataset(
    factors: pd.DataFrame,
    targets: pd.DataFrame,
    target_column: str,
    exclude_tickers: list[str] | None = None,
) -> pd.DataFrame:
    exclude_tickers = [ticker.upper() for ticker in (exclude_tickers or [])]

    dataset = factors.loc[:, ["date", "ticker", *FACTOR_COLUMNS]].merge(
        targets.loc[:, ["date", "ticker", target_column]],
        on=["date", "ticker"],
        how="inner",
        validate="one_to_one",
    )

    if exclude_tickers:
        dataset = dataset.loc[~dataset["ticker"].isin(exclude_tickers)].copy()

    required_columns = [*FACTOR_COLUMNS, target_column]
    dataset = dataset.dropna(subset=required_columns)
    return dataset.sort_values(["date", "ticker"]).reset_index(drop=True)


def save_model_dataset(dataset: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)


def validate_columns(frame: pd.DataFrame, required_columns: list[str], input_path: Path) -> None:
    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"{input_path} is missing required columns: {missing}")
