from __future__ import annotations

from pathlib import Path

import pandas as pd

from qar.backtest import run_long_short_backtest, summarize_backtest
from qar.factors import FACTOR_COLUMNS
from qar.portfolio import build_long_short_weights
from qar.sweep import DEFAULT_EXPOSURE_COLUMNS, calculate_average_exposures, filter_dataset_by_date
from qar.walk_forward import run_walk_forward_factor_selection


RISK_FACTOR_COLUMNS = {"market_beta_60d", "volatility_20d", "volatility_60d"}
CLEAN_FACTOR_COLUMNS = [factor for factor in FACTOR_COLUMNS if factor not in RISK_FACTOR_COLUMNS]


def load_benchmark_targets(input_path: Path, target_column: str, benchmark_ticker: str) -> pd.DataFrame:
    targets = pd.read_csv(input_path, parse_dates=["date"])
    required_columns = {"date", "ticker", target_column}
    missing_columns = required_columns.difference(targets.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{input_path} is missing required columns: {missing}")

    targets["ticker"] = targets["ticker"].astype(str).str.upper()
    benchmark = targets.loc[targets["ticker"].eq(benchmark_ticker.upper()), ["date", target_column]].copy()
    benchmark = benchmark.rename(columns={target_column: "benchmark_forward_return"})
    return benchmark.sort_values("date").reset_index(drop=True)


def run_risk_checks(
    dataset: pd.DataFrame,
    benchmark_targets: pd.DataFrame,
    target_column: str,
    factor_column: str,
    first_test_year: int,
    long_count: int,
    short_count: int,
    rebalance_every: int,
    cost_bps: float,
    gross_exposure: float,
    lower_gross_exposure: float,
    target_horizon: int,
    min_assets: int,
    min_ic_observations: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    start_date = f"{first_test_year}-01-01"
    out_of_sample = filter_dataset_by_date(dataset, start_date=start_date, end_date=None)
    scenarios = []

    scenarios.append(
        build_scenario_result(
            name=f"{factor_column}_baseline_gross_{gross_exposure:g}",
            dataset=out_of_sample,
            factor_column=factor_column,
            target_column=target_column,
            long_count=long_count,
            short_count=short_count,
            rebalance_every=rebalance_every,
            long_highest=True,
            gross_exposure=gross_exposure,
            beta_neutral=False,
            cost_bps=cost_bps,
            description="Dollar-neutral long high factor, short low factor.",
        )
    )
    scenarios.append(
        build_scenario_result(
            name=f"{factor_column}_lower_gross_{lower_gross_exposure:g}",
            dataset=out_of_sample,
            factor_column=factor_column,
            target_column=target_column,
            long_count=long_count,
            short_count=short_count,
            rebalance_every=rebalance_every,
            long_highest=True,
            gross_exposure=lower_gross_exposure,
            beta_neutral=False,
            cost_bps=cost_bps,
            description="Lower-gross dollar-neutral long high factor, short low factor.",
        )
    )
    scenarios.append(
        build_scenario_result(
            name=f"{factor_column}_beta_neutral_gross_{gross_exposure:g}",
            dataset=out_of_sample,
            factor_column=factor_column,
            target_column=target_column,
            long_count=long_count,
            short_count=short_count,
            rebalance_every=rebalance_every,
            long_highest=True,
            gross_exposure=gross_exposure,
            beta_neutral=True,
            cost_bps=cost_bps,
            description="Beta-neutral long high factor, short low factor.",
        )
    )

    clean_weights, clean_selections = run_walk_forward_factor_selection(
        dataset=dataset,
        target_column=target_column,
        first_test_year=first_test_year,
        long_count=long_count,
        short_count=short_count,
        rebalance_every=rebalance_every,
        target_horizon=target_horizon,
        factor_columns=CLEAN_FACTOR_COLUMNS,
        selection_metric="abs_mean_ic",
        min_assets=min_assets,
        min_ic_observations=min_ic_observations,
    )
    clean_backtest = run_long_short_backtest(
        weights=clean_weights,
        dataset=dataset,
        target_column=target_column,
        cost_bps=cost_bps,
    )
    scenarios.append(
        {
            "name": "clean_factor_walk_forward",
            "description": "Walk-forward selector excluding beta and volatility factors.",
            "weights": clean_weights,
            "backtest": clean_backtest,
            "extra": {
                "selected_factors": ";".join(clean_selections["selected_factor"].astype(str).unique()),
                "gross_exposure_target": gross_exposure,
                "beta_neutral": False,
            },
        }
    )

    summary = summarize_scenarios(scenarios, dataset=dataset, periods_per_year=252 / rebalance_every)
    yearly = summarize_scenarios_by_year(scenarios, periods_per_year=252 / rebalance_every)
    spy_regime = summarize_scenarios_by_spy_regime(
        scenarios=scenarios,
        benchmark_targets=benchmark_targets,
        periods_per_year=252 / rebalance_every,
    )
    return summary, yearly, spy_regime


def build_scenario_result(
    name: str,
    dataset: pd.DataFrame,
    factor_column: str,
    target_column: str,
    long_count: int,
    short_count: int,
    rebalance_every: int,
    long_highest: bool,
    gross_exposure: float,
    beta_neutral: bool,
    cost_bps: float,
    description: str,
) -> dict[str, object]:
    weights = build_long_short_weights(
        dataset=dataset,
        factor_column=factor_column,
        long_count=long_count,
        short_count=short_count,
        rebalance_every=rebalance_every,
        long_highest=long_highest,
        gross_exposure=gross_exposure,
        beta_neutral=beta_neutral,
    )
    backtest = run_long_short_backtest(
        weights=weights,
        dataset=dataset,
        target_column=target_column,
        cost_bps=cost_bps,
    )
    return {
        "name": name,
        "description": description,
        "weights": weights,
        "backtest": backtest,
        "extra": {
            "selected_factors": factor_column,
            "gross_exposure_target": gross_exposure,
            "beta_neutral": beta_neutral,
        },
    }


def summarize_scenarios(
    scenarios: list[dict[str, object]],
    dataset: pd.DataFrame,
    periods_per_year: float,
) -> pd.DataFrame:
    rows = []
    for scenario in scenarios:
        summary = summarize_backtest(scenario["backtest"], periods_per_year=periods_per_year).iloc[0].to_dict()
        exposures = calculate_average_exposures(
            weights=scenario["weights"],
            dataset=dataset,
            exposure_columns=DEFAULT_EXPOSURE_COLUMNS,
        )
        row = {
            "scenario": scenario["name"],
            "description": scenario["description"],
            **scenario["extra"],
            **summary,
            **exposures,
        }
        rows.append(row)

    return pd.DataFrame(rows).sort_values("net_sharpe", ascending=False).reset_index(drop=True)


def summarize_scenarios_by_year(
    scenarios: list[dict[str, object]],
    periods_per_year: float,
) -> pd.DataFrame:
    rows = []
    for scenario in scenarios:
        backtest = scenario["backtest"].copy()
        backtest["year"] = backtest["date"].dt.year
        for year, year_values in backtest.groupby("year", sort=True):
            summary = summarize_backtest(reset_equity(year_values), periods_per_year=periods_per_year).iloc[0].to_dict()
            rows.append({"scenario": scenario["name"], "year": year, **summary})

    return pd.DataFrame(rows).sort_values(["scenario", "year"]).reset_index(drop=True)


def summarize_scenarios_by_spy_regime(
    scenarios: list[dict[str, object]],
    benchmark_targets: pd.DataFrame,
    periods_per_year: float,
) -> pd.DataFrame:
    rows = []
    for scenario in scenarios:
        backtest = scenario["backtest"].merge(benchmark_targets, on="date", how="left")
        backtest = backtest.dropna(subset=["benchmark_forward_return"]).copy()
        backtest["regime"] = backtest["benchmark_forward_return"].ge(0).map({True: "spy_up", False: "spy_down"})
        for regime, regime_values in backtest.groupby("regime", sort=True):
            summary = summarize_backtest(reset_equity(regime_values), periods_per_year=periods_per_year).iloc[0].to_dict()
            rows.append(
                {
                    "scenario": scenario["name"],
                    "regime": regime,
                    "average_spy_forward_return": regime_values["benchmark_forward_return"].mean(),
                    **summary,
                }
            )

    return pd.DataFrame(rows).sort_values(["scenario", "regime"]).reset_index(drop=True)


def reset_equity(backtest: pd.DataFrame) -> pd.DataFrame:
    reset = backtest.copy()
    reset["gross_equity"] = (1 + reset["gross_return"]).cumprod()
    reset["net_equity"] = (1 + reset["net_return"]).cumprod()
    return reset


def save_risk_check_report(report: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
