from __future__ import annotations

from pathlib import Path

import pandas as pd


TARGET_HORIZONS = (1, 5, 20)
TARGET_COLUMNS = [f"forward_return_{horizon}d" for horizon in TARGET_HORIZONS]


def build_targets(prices: pd.DataFrame, horizons: tuple[int, ...] = TARGET_HORIZONS) -> pd.DataFrame:
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    targets = prices.loc[:, ["date", "ticker"]].copy()
    grouped_adj_close = prices.groupby("ticker", group_keys=False)["adj_close"]

    for horizon in horizons:
        future_adj_close = grouped_adj_close.shift(-horizon)
        targets[f"forward_return_{horizon}d"] = future_adj_close / prices["adj_close"] - 1

    return targets.sort_values(["date", "ticker"]).reset_index(drop=True)


def save_targets(targets: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    targets.to_csv(output_path, index=False)
