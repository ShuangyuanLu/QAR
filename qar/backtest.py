from __future__ import annotations

from pathlib import Path

import pandas as pd

from qar.dataset import validate_columns


def load_weights(input_path: Path) -> pd.DataFrame:
    weights = pd.read_csv(input_path, parse_dates=["date"])
    validate_columns(weights, ["date", "ticker", "weight"], input_path)
    weights["ticker"] = weights["ticker"].astype(str).str.upper()
    return weights.sort_values(["date", "ticker"]).reset_index(drop=True)


def load_backtest_dataset(input_path: Path, target_column: str) -> pd.DataFrame:
    dataset = pd.read_csv(input_path, parse_dates=["date"])
    validate_columns(dataset, ["date", "ticker", target_column], input_path)
    dataset["ticker"] = dataset["ticker"].astype(str).str.upper()
    return dataset.sort_values(["date", "ticker"]).reset_index(drop=True)


def run_long_short_backtest(
    weights: pd.DataFrame,
    dataset: pd.DataFrame,
    target_column: str,
    cost_bps: float,
) -> pd.DataFrame:
    validate_columns(dataset, ["date", "ticker", target_column], Path("dataset"))
    returns = weights.merge(
        dataset.loc[:, ["date", "ticker", target_column]],
        on=["date", "ticker"],
        how="left",
        validate="one_to_one",
    )
    if returns[target_column].isna().any():
        missing = returns.loc[returns[target_column].isna(), ["date", "ticker"]].head()
        raise ValueError(f"Weights contain date/ticker rows missing from dataset returns:\n{missing}")

    rows = []
    previous_weights = pd.Series(dtype=float)
    for date, date_values in returns.groupby("date", sort=True):
        current_weights = date_values.set_index("ticker")["weight"]
        turnover = calculate_turnover(previous_weights=previous_weights, current_weights=current_weights)
        transaction_cost = turnover * cost_bps / 10_000

        weighted_returns = date_values["weight"] * date_values[target_column]
        long_values = date_values.loc[date_values["weight"].gt(0)]
        short_values = date_values.loc[date_values["weight"].lt(0)]

        long_leg_return = (long_values["weight"] * long_values[target_column]).sum()
        short_leg_return = (short_values["weight"].abs() * short_values[target_column]).sum()
        gross_return = weighted_returns.sum()
        net_return = gross_return - transaction_cost

        rows.append(
            {
                "date": date,
                "gross_return": gross_return,
                "long_leg_return": long_leg_return,
                "short_leg_return": short_leg_return,
                "net_return": net_return,
                "turnover": turnover,
                "transaction_cost": transaction_cost,
                "gross_exposure": date_values["weight"].abs().sum(),
                "net_exposure": date_values["weight"].sum(),
                "long_count": len(long_values),
                "short_count": len(short_values),
            }
        )
        previous_weights = current_weights

    backtest = pd.DataFrame.from_records(rows)
    backtest["gross_equity"] = (1 + backtest["gross_return"]).cumprod()
    backtest["net_equity"] = (1 + backtest["net_return"]).cumprod()
    return backtest


def calculate_turnover(previous_weights: pd.Series, current_weights: pd.Series) -> float:
    tickers = previous_weights.index.union(current_weights.index)
    previous = previous_weights.reindex(tickers, fill_value=0.0)
    current = current_weights.reindex(tickers, fill_value=0.0)
    return 0.5 * (current - previous).abs().sum()


def summarize_backtest(backtest: pd.DataFrame, periods_per_year: float) -> pd.DataFrame:
    if backtest.empty:
        return pd.DataFrame()

    net_returns = backtest["net_return"]
    gross_returns = backtest["gross_return"]
    net_equity = backtest["net_equity"]
    gross_equity = backtest["gross_equity"]

    summary = {
        "periods": len(backtest),
        "start_date": backtest["date"].min().date(),
        "end_date": backtest["date"].max().date(),
        "periods_per_year": periods_per_year,
        "gross_total_return": gross_equity.iloc[-1] - 1,
        "net_total_return": net_equity.iloc[-1] - 1,
        "gross_annualized_return": annualize_total_return(gross_equity.iloc[-1] - 1, len(backtest), periods_per_year),
        "net_annualized_return": annualize_total_return(net_equity.iloc[-1] - 1, len(backtest), periods_per_year),
        "gross_annualized_volatility": gross_returns.std() * periods_per_year**0.5,
        "net_annualized_volatility": net_returns.std() * periods_per_year**0.5,
        "gross_sharpe": annualized_sharpe(gross_returns, periods_per_year),
        "net_sharpe": annualized_sharpe(net_returns, periods_per_year),
        "max_drawdown": calculate_max_drawdown(net_equity),
        "win_rate": net_returns.gt(0).mean(),
        "average_gross_return": gross_returns.mean(),
        "average_net_return": net_returns.mean(),
        "average_turnover": backtest["turnover"].mean(),
        "average_transaction_cost": backtest["transaction_cost"].mean(),
        "average_gross_exposure": backtest["gross_exposure"].mean(),
        "average_net_exposure": backtest["net_exposure"].mean(),
    }
    return pd.DataFrame([summary])


def annualize_total_return(total_return: float, periods: int, periods_per_year: float) -> float:
    if periods <= 0 or total_return <= -1:
        return float("nan")
    return (1 + total_return) ** (periods_per_year / periods) - 1


def annualized_sharpe(returns: pd.Series, periods_per_year: float) -> float:
    volatility = returns.std()
    if volatility == 0 or pd.isna(volatility):
        return float("nan")
    return returns.mean() / volatility * periods_per_year**0.5


def calculate_max_drawdown(equity: pd.Series) -> float:
    drawdown = equity / equity.cummax() - 1
    return drawdown.min()


def save_backtest(backtest: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    backtest.to_csv(output_path, index=False)


def save_backtest_summary(summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
