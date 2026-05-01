from __future__ import annotations

from pathlib import Path

import pandas as pd

from qar.dataset import validate_columns


def load_portfolio_dataset(input_path: Path, factor_column: str, target_column: str) -> pd.DataFrame:
    dataset = pd.read_csv(input_path, parse_dates=["date"])
    validate_columns(dataset, ["date", "ticker", factor_column, target_column], input_path)
    dataset["ticker"] = dataset["ticker"].astype(str).str.upper()
    return dataset.sort_values(["date", "ticker"]).reset_index(drop=True)


def build_long_short_weights(
    dataset: pd.DataFrame,
    factor_column: str,
    long_count: int,
    short_count: int,
    rebalance_every: int,
    long_highest: bool = True,
    gross_exposure: float = 2.0,
    beta_neutral: bool = False,
    beta_column: str = "market_beta_60d",
) -> pd.DataFrame:
    if long_count <= 0 or short_count <= 0:
        raise ValueError("long_count and short_count must be positive.")
    if rebalance_every <= 0:
        raise ValueError("rebalance_every must be positive.")

    rebalance_dates = get_rebalance_dates(dataset, rebalance_every=rebalance_every)
    return build_long_short_weights_for_dates(
        dataset=dataset,
        factor_column=factor_column,
        long_count=long_count,
        short_count=short_count,
        rebalance_dates=rebalance_dates,
        long_highest=long_highest,
        gross_exposure=gross_exposure,
        beta_neutral=beta_neutral,
        beta_column=beta_column,
    )


def build_long_short_weights_for_dates(
    dataset: pd.DataFrame,
    factor_column: str,
    long_count: int,
    short_count: int,
    rebalance_dates: pd.Series | list[pd.Timestamp],
    long_highest: bool = True,
    rebalance_number_start: int = 0,
    extra_columns: dict[str, object] | None = None,
    gross_exposure: float = 2.0,
    beta_neutral: bool = False,
    beta_column: str = "market_beta_60d",
) -> pd.DataFrame:
    if long_count <= 0 or short_count <= 0:
        raise ValueError("long_count and short_count must be positive.")
    if gross_exposure <= 0:
        raise ValueError("gross_exposure must be positive.")

    extra_columns = {
        "gross_exposure_target": gross_exposure,
        "beta_neutral": beta_neutral,
        **(extra_columns or {}),
    }
    records = []
    date_columns = ["date", "ticker", factor_column]
    if beta_neutral and beta_column not in date_columns:
        date_columns.append(beta_column)

    for rebalance_number, date in enumerate(rebalance_dates, start=rebalance_number_start):
        date_values = dataset.loc[dataset["date"].eq(date), date_columns].dropna()
        if len(date_values) < long_count + short_count:
            continue

        date_values = date_values.copy()
        date_values["signal"] = date_values[factor_column] if long_highest else -date_values[factor_column]
        date_values = date_values.sort_values(["signal", "ticker"], ascending=[False, True], kind="mergesort")
        date_values["rank"] = range(1, len(date_values) + 1)

        long_rows = date_values.head(long_count)
        short_rows = date_values.tail(short_count)
        long_leg_exposure, short_leg_exposure = calculate_leg_exposures(
            long_rows=long_rows,
            short_rows=short_rows,
            gross_exposure=gross_exposure,
            beta_neutral=beta_neutral,
            beta_column=beta_column,
        )

        records.extend(
            build_weight_records(
                rows=long_rows,
                rebalance_number=rebalance_number,
                factor_column=factor_column,
                side="long",
                weight=long_leg_exposure / long_count,
                extra_columns={**extra_columns, "long_leg_exposure": long_leg_exposure, "short_leg_exposure": short_leg_exposure},
            )
        )
        records.extend(
            build_weight_records(
                rows=short_rows,
                rebalance_number=rebalance_number,
                factor_column=factor_column,
                side="short",
                weight=-short_leg_exposure / short_count,
                extra_columns={**extra_columns, "long_leg_exposure": long_leg_exposure, "short_leg_exposure": short_leg_exposure},
            )
        )

    weights = pd.DataFrame.from_records(
        records
    )
    if weights.empty:
        columns = ["date", "ticker", "weight", "side", "factor", "factor_value", "rank", "rebalance_number"]
        return pd.DataFrame(columns=[*columns, *extra_columns.keys()])
    return weights.sort_values(["date", "side", "rank", "ticker"]).reset_index(drop=True)


def get_rebalance_dates(dataset: pd.DataFrame, rebalance_every: int) -> pd.Series:
    dates = pd.Series(dataset["date"].drop_duplicates().sort_values().to_numpy())
    return dates.iloc[::rebalance_every].reset_index(drop=True)


def calculate_leg_exposures(
    long_rows: pd.DataFrame,
    short_rows: pd.DataFrame,
    gross_exposure: float,
    beta_neutral: bool,
    beta_column: str,
) -> tuple[float, float]:
    if not beta_neutral:
        return gross_exposure / 2, gross_exposure / 2

    long_beta = long_rows[beta_column].mean()
    short_beta = short_rows[beta_column].mean()
    denominator = long_beta + short_beta

    if pd.isna(denominator) or denominator <= 0 or long_beta <= 0 or short_beta <= 0:
        return gross_exposure / 2, gross_exposure / 2

    long_leg_exposure = gross_exposure * short_beta / denominator
    short_leg_exposure = gross_exposure * long_beta / denominator
    return long_leg_exposure, short_leg_exposure


def build_weight_records(
    rows: pd.DataFrame,
    rebalance_number: int,
    factor_column: str,
    side: str,
    weight: float,
    extra_columns: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    extra_columns = extra_columns or {}
    records = []
    for row in rows.itertuples(index=False):
        record = {
            "date": row.date,
            "ticker": row.ticker,
            "weight": weight,
            "side": side,
            "factor": factor_column,
            "factor_value": getattr(row, factor_column),
            "rank": row.rank,
            "rebalance_number": rebalance_number,
        }
        record.update(extra_columns)
        records.append(record)
    return records


def save_weights(weights: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    weights.to_csv(output_path, index=False)
