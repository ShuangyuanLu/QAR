from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qar.config import (
    DEFAULT_BACKTEST_OUTPUT,
    DEFAULT_BACKTEST_SUMMARY_OUTPUT,
    DEFAULT_COST_BPS,
    DEFAULT_DATASET_OUTPUT,
    DEFAULT_DAILY_IC_OUTPUT,
    DEFAULT_DIAGNOSTICS_OUTPUT,
    DEFAULT_FACTOR_CORRELATION_OUTPUT,
    DEFAULT_FACTOR_SWEEP_OUTPUT,
    DEFAULT_FACTORS_OUTPUT,
    DEFAULT_FIGURES_DIR,
    DEFAULT_IC_BY_YEAR_OUTPUT,
    DEFAULT_MODEL_TARGET,
    DEFAULT_OUTPUT,
    DEFAULT_PERIODS_PER_YEAR,
    DEFAULT_PORTFOLIO_FACTOR,
    DEFAULT_QUANTILE_RETURNS_OUTPUT,
    DEFAULT_REBALANCE_EVERY,
    DEFAULT_RISK_CHECK_SPY_REGIME_OUTPUT,
    DEFAULT_RISK_CHECK_SUMMARY_OUTPUT,
    DEFAULT_RISK_CHECK_YEARLY_OUTPUT,
    DEFAULT_REPORT_OUTPUT,
    DEFAULT_ROLLING_IC_OUTPUT,
    DEFAULT_LONG_COUNT,
    DEFAULT_MIN_IC_OBSERVATIONS,
    DEFAULT_START,
    DEFAULT_SHORT_COUNT,
    DEFAULT_TARGETS_OUTPUT,
    DEFAULT_TICKERS,
    DEFAULT_WALK_FORWARD_BACKTEST_OUTPUT,
    DEFAULT_WALK_FORWARD_BACKTEST_SUMMARY_OUTPUT,
    DEFAULT_WALK_FORWARD_FIRST_TEST_YEAR,
    DEFAULT_WALK_FORWARD_SELECTIONS_OUTPUT,
    DEFAULT_WALK_FORWARD_WEIGHTS_OUTPUT,
    DEFAULT_WEIGHTS_OUTPUT,
)
from qar.backtest import (
    load_backtest_dataset,
    load_weights,
    run_long_short_backtest,
    save_backtest,
    save_backtest_summary,
    summarize_backtest,
)
from qar.dataset import build_model_dataset, load_factors, load_targets, save_model_dataset
from qar.data import download_prices, load_prices, parse_tickers, save_prices
from qar.diagnostics import (
    build_factor_correlation_matrix,
    build_ic_by_year,
    build_quantile_returns,
    build_rolling_ic,
    calculate_daily_rank_ic,
    load_model_dataset,
    save_report,
    summarize_daily_rank_ic,
)
from qar.factors import FACTOR_COLUMNS
from qar.factors import build_factors, save_factors
from qar.portfolio import build_long_short_weights, load_portfolio_dataset, save_weights
from qar.quality import build_data_quality_report
from qar.reporting import make_report
from qar.risk_checks import load_benchmark_targets, run_risk_checks, save_risk_check_report
from qar.sweep import parse_float_list, run_factor_sweep, save_factor_sweep
from qar.targets import build_targets, save_targets
from qar.walk_forward import infer_target_horizon, run_walk_forward_factor_selection, save_walk_forward_selections


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quant alpha research system.")
    subparsers = parser.add_subparsers(dest="command")

    download_parser = subparsers.add_parser("download", help="Download and cache daily stock prices.")
    download_parser.add_argument(
        "--tickers",
        default=",".join(DEFAULT_TICKERS),
        help="Comma-separated ticker list, for example AAPL,MSFT,NVDA.",
    )
    download_parser.add_argument("--start", default=DEFAULT_START, help="Start date, YYYY-MM-DD.")
    download_parser.add_argument("--end", default=None, help="End date, YYYY-MM-DD. Defaults to latest available.")
    download_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="CSV output path.")

    check_parser = subparsers.add_parser("check-data", help="Run data quality checks on saved prices.")
    check_parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT, help="Input prices CSV path.")

    factors_parser = subparsers.add_parser("build-factors", help="Construct alpha factors from saved prices.")
    factors_parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT, help="Input prices CSV path.")
    factors_parser.add_argument("--output", type=Path, default=DEFAULT_FACTORS_OUTPUT, help="Output factors CSV path.")
    factors_parser.add_argument("--benchmark", default="SPY", help="Benchmark ticker for market beta.")

    targets_parser = subparsers.add_parser("build-targets", help="Construct forward-return targets from saved prices.")
    targets_parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT, help="Input prices CSV path.")
    targets_parser.add_argument("--output", type=Path, default=DEFAULT_TARGETS_OUTPUT, help="Output targets CSV path.")

    dataset_parser = subparsers.add_parser("build-dataset", help="Merge factors and targets for modeling.")
    dataset_parser.add_argument("--factors", type=Path, default=DEFAULT_FACTORS_OUTPUT, help="Input factors CSV path.")
    dataset_parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS_OUTPUT, help="Input targets CSV path.")
    dataset_parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_OUTPUT, help="Output dataset CSV path.")
    dataset_parser.add_argument("--target", default=DEFAULT_MODEL_TARGET, help="Target column to predict.")
    dataset_parser.add_argument(
        "--exclude-tickers",
        default="SPY",
        help="Comma-separated tickers to exclude from the modeling universe.",
    )

    diagnostics_parser = subparsers.add_parser(
        "factor-diagnostics",
        help="Measure factor rank IC against a forward-return target.",
    )
    diagnostics_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_OUTPUT, help="Input dataset CSV path.")
    diagnostics_parser.add_argument("--target", default=DEFAULT_MODEL_TARGET, help="Target column to test.")
    diagnostics_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DIAGNOSTICS_OUTPUT,
        help="Output IC summary CSV path.",
    )
    diagnostics_parser.add_argument(
        "--daily-ic-output",
        type=Path,
        default=DEFAULT_DAILY_IC_OUTPUT,
        help="Output daily IC CSV path.",
    )
    diagnostics_parser.add_argument(
        "--ic-by-year-output",
        type=Path,
        default=DEFAULT_IC_BY_YEAR_OUTPUT,
        help="Output yearly IC CSV path.",
    )
    diagnostics_parser.add_argument(
        "--rolling-ic-output",
        type=Path,
        default=DEFAULT_ROLLING_IC_OUTPUT,
        help="Output rolling IC CSV path.",
    )
    diagnostics_parser.add_argument(
        "--factor-correlation-output",
        type=Path,
        default=DEFAULT_FACTOR_CORRELATION_OUTPUT,
        help="Output average factor rank correlation CSV path.",
    )
    diagnostics_parser.add_argument(
        "--quantile-returns-output",
        type=Path,
        default=DEFAULT_QUANTILE_RETURNS_OUTPUT,
        help="Output quantile return CSV path.",
    )
    diagnostics_parser.add_argument(
        "--min-assets",
        type=int,
        default=5,
        help="Minimum stocks required on a date to calculate IC.",
    )
    diagnostics_parser.add_argument(
        "--rolling-window",
        type=int,
        default=252,
        help="Rolling IC window in trading days.",
    )
    diagnostics_parser.add_argument(
        "--rolling-min-periods",
        type=int,
        default=60,
        help="Minimum IC observations required before writing rolling IC.",
    )
    diagnostics_parser.add_argument("--quantiles", type=int, default=5, help="Number of factor quantile buckets.")

    portfolio_parser = subparsers.add_parser("build-portfolio", help="Build equal-weight long-short portfolio weights.")
    portfolio_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_OUTPUT, help="Input dataset CSV path.")
    portfolio_parser.add_argument("--factor", default=DEFAULT_PORTFOLIO_FACTOR, help="Factor column used for ranking.")
    portfolio_parser.add_argument("--target", default=DEFAULT_MODEL_TARGET, help="Target column available in the dataset.")
    portfolio_parser.add_argument("--output", type=Path, default=DEFAULT_WEIGHTS_OUTPUT, help="Output weights CSV path.")
    portfolio_parser.add_argument("--long-count", type=int, default=DEFAULT_LONG_COUNT, help="Number of long stocks.")
    portfolio_parser.add_argument("--short-count", type=int, default=DEFAULT_SHORT_COUNT, help="Number of short stocks.")
    portfolio_parser.add_argument("--gross-exposure", type=float, default=2.0, help="Target gross exposure.")
    portfolio_parser.add_argument(
        "--beta-neutral",
        action="store_true",
        help="Scale long and short legs to approximately neutralize market beta.",
    )
    portfolio_parser.add_argument(
        "--rebalance-every",
        type=int,
        default=DEFAULT_REBALANCE_EVERY,
        help="Rebalance every N trading dates in the dataset.",
    )
    portfolio_parser.add_argument(
        "--long-lowest",
        action="store_true",
        help="Long the lowest factor values instead of the highest.",
    )

    backtest_parser = subparsers.add_parser("backtest", help="Backtest long-short weights against forward returns.")
    backtest_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_OUTPUT, help="Input dataset CSV path.")
    backtest_parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_OUTPUT, help="Input weights CSV path.")
    backtest_parser.add_argument("--target", default=DEFAULT_MODEL_TARGET, help="Target return column.")
    backtest_parser.add_argument("--output", type=Path, default=DEFAULT_BACKTEST_OUTPUT, help="Output returns CSV path.")
    backtest_parser.add_argument(
        "--summary-output",
        type=Path,
        default=DEFAULT_BACKTEST_SUMMARY_OUTPUT,
        help="Output summary metrics CSV path.",
    )
    backtest_parser.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS, help="Cost in bps per turnover.")
    backtest_parser.add_argument(
        "--periods-per-year",
        type=float,
        default=DEFAULT_PERIODS_PER_YEAR,
        help="Number of backtest periods per year for annualized metrics.",
    )

    walk_forward_parser = subparsers.add_parser(
        "walk-forward",
        help="Select factors using past IC, build out-of-sample weights, and backtest them.",
    )
    walk_forward_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_OUTPUT, help="Input dataset CSV path.")
    walk_forward_parser.add_argument("--target", default=DEFAULT_MODEL_TARGET, help="Target return column.")
    walk_forward_parser.add_argument(
        "--first-test-year",
        type=int,
        default=DEFAULT_WALK_FORWARD_FIRST_TEST_YEAR,
        help="First calendar year to trade out of sample.",
    )
    walk_forward_parser.add_argument(
        "--selection-metric",
        choices=["abs_mean_ic", "mean_ic", "abs_t_stat"],
        default="abs_mean_ic",
        help="Metric used to choose the factor from prior data.",
    )
    walk_forward_parser.add_argument(
        "--target-horizon",
        type=int,
        default=None,
        help="Trading-day target horizon used to purge recent training labels. Defaults to inferred horizon.",
    )
    walk_forward_parser.add_argument("--long-count", type=int, default=DEFAULT_LONG_COUNT, help="Number of long stocks.")
    walk_forward_parser.add_argument("--short-count", type=int, default=DEFAULT_SHORT_COUNT, help="Number of short stocks.")
    walk_forward_parser.add_argument(
        "--rebalance-every",
        type=int,
        default=DEFAULT_REBALANCE_EVERY,
        help="Rebalance every N trading dates in the dataset.",
    )
    walk_forward_parser.add_argument(
        "--min-assets",
        type=int,
        default=5,
        help="Minimum stocks required on a date to calculate IC.",
    )
    walk_forward_parser.add_argument(
        "--min-ic-observations",
        type=int,
        default=DEFAULT_MIN_IC_OBSERVATIONS,
        help="Minimum daily IC observations required to select a factor.",
    )
    walk_forward_parser.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS, help="Cost in bps per turnover.")
    walk_forward_parser.add_argument(
        "--periods-per-year",
        type=float,
        default=DEFAULT_PERIODS_PER_YEAR,
        help="Number of backtest periods per year for annualized metrics.",
    )
    walk_forward_parser.add_argument(
        "--weights-output",
        type=Path,
        default=DEFAULT_WALK_FORWARD_WEIGHTS_OUTPUT,
        help="Output walk-forward weights CSV path.",
    )
    walk_forward_parser.add_argument(
        "--selections-output",
        type=Path,
        default=DEFAULT_WALK_FORWARD_SELECTIONS_OUTPUT,
        help="Output yearly factor selections CSV path.",
    )
    walk_forward_parser.add_argument(
        "--backtest-output",
        type=Path,
        default=DEFAULT_WALK_FORWARD_BACKTEST_OUTPUT,
        help="Output walk-forward backtest returns CSV path.",
    )
    walk_forward_parser.add_argument(
        "--summary-output",
        type=Path,
        default=DEFAULT_WALK_FORWARD_BACKTEST_SUMMARY_OUTPUT,
        help="Output walk-forward backtest summary CSV path.",
    )

    sweep_parser = subparsers.add_parser(
        "factor-sweep",
        help="Backtest every factor in both directions with cost sensitivity.",
    )
    sweep_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_OUTPUT, help="Input dataset CSV path.")
    sweep_parser.add_argument("--target", default=DEFAULT_MODEL_TARGET, help="Target return column.")
    sweep_parser.add_argument("--output", type=Path, default=DEFAULT_FACTOR_SWEEP_OUTPUT, help="Output sweep CSV path.")
    sweep_parser.add_argument("--long-count", type=int, default=DEFAULT_LONG_COUNT, help="Number of long stocks.")
    sweep_parser.add_argument("--short-count", type=int, default=DEFAULT_SHORT_COUNT, help="Number of short stocks.")
    sweep_parser.add_argument(
        "--rebalance-every",
        type=int,
        default=DEFAULT_REBALANCE_EVERY,
        help="Rebalance every N trading dates in the dataset.",
    )
    sweep_parser.add_argument(
        "--cost-bps-list",
        default="0,5,10,25",
        help="Comma-separated costs in bps per turnover.",
    )
    sweep_parser.add_argument("--start-date", default=None, help="Optional inclusive start date, YYYY-MM-DD.")
    sweep_parser.add_argument("--end-date", default=None, help="Optional inclusive end date, YYYY-MM-DD.")

    risk_parser = subparsers.add_parser(
        "risk-checks",
        help="Run risk-control checks before writing the research report.",
    )
    risk_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_OUTPUT, help="Input dataset CSV path.")
    risk_parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS_OUTPUT, help="Input targets CSV path.")
    risk_parser.add_argument("--target", default=DEFAULT_MODEL_TARGET, help="Target return column.")
    risk_parser.add_argument("--benchmark", default="SPY", help="Benchmark ticker for SPY regime checks.")
    risk_parser.add_argument("--factor", default=DEFAULT_PORTFOLIO_FACTOR, help="Primary factor to stress test.")
    risk_parser.add_argument(
        "--first-test-year",
        type=int,
        default=DEFAULT_WALK_FORWARD_FIRST_TEST_YEAR,
        help="First out-of-sample year for checks.",
    )
    risk_parser.add_argument("--long-count", type=int, default=DEFAULT_LONG_COUNT, help="Number of long stocks.")
    risk_parser.add_argument("--short-count", type=int, default=DEFAULT_SHORT_COUNT, help="Number of short stocks.")
    risk_parser.add_argument(
        "--rebalance-every",
        type=int,
        default=DEFAULT_REBALANCE_EVERY,
        help="Rebalance every N trading dates in the dataset.",
    )
    risk_parser.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS, help="Cost in bps per turnover.")
    risk_parser.add_argument("--gross-exposure", type=float, default=2.0, help="Baseline target gross exposure.")
    risk_parser.add_argument(
        "--lower-gross-exposure",
        type=float,
        default=1.0,
        help="Lower-gross target exposure for the risk check.",
    )
    risk_parser.add_argument(
        "--target-horizon",
        type=int,
        default=None,
        help="Trading-day target horizon. Defaults to inferred horizon.",
    )
    risk_parser.add_argument(
        "--min-assets",
        type=int,
        default=5,
        help="Minimum stocks required on a date to calculate IC.",
    )
    risk_parser.add_argument(
        "--min-ic-observations",
        type=int,
        default=DEFAULT_MIN_IC_OBSERVATIONS,
        help="Minimum daily IC observations required to select a factor.",
    )
    risk_parser.add_argument(
        "--summary-output",
        type=Path,
        default=DEFAULT_RISK_CHECK_SUMMARY_OUTPUT,
        help="Output risk-check summary CSV path.",
    )
    risk_parser.add_argument(
        "--yearly-output",
        type=Path,
        default=DEFAULT_RISK_CHECK_YEARLY_OUTPUT,
        help="Output yearly risk-check CSV path.",
    )
    risk_parser.add_argument(
        "--spy-regime-output",
        type=Path,
        default=DEFAULT_RISK_CHECK_SPY_REGIME_OUTPUT,
        help="Output SPY regime risk-check CSV path.",
    )

    report_parser = subparsers.add_parser("make-report", help="Generate report figures and markdown summary.")
    report_parser.add_argument(
        "--fixed-backtest",
        type=Path,
        default=DEFAULT_BACKTEST_OUTPUT,
        help="Input fixed-factor backtest returns CSV path.",
    )
    report_parser.add_argument(
        "--walk-forward-backtest",
        type=Path,
        default=DEFAULT_WALK_FORWARD_BACKTEST_OUTPUT,
        help="Input walk-forward backtest returns CSV path.",
    )
    report_parser.add_argument(
        "--factor-diagnostics",
        type=Path,
        default=DEFAULT_DIAGNOSTICS_OUTPUT,
        help="Input factor diagnostics CSV path.",
    )
    report_parser.add_argument(
        "--rolling-ic",
        type=Path,
        default=DEFAULT_ROLLING_IC_OUTPUT,
        help="Input rolling IC CSV path.",
    )
    report_parser.add_argument(
        "--factor-sweep-oos",
        type=Path,
        default=Path("reports/factor_sweep_oos.csv"),
        help="Input out-of-sample factor sweep CSV path.",
    )
    report_parser.add_argument(
        "--risk-summary",
        type=Path,
        default=DEFAULT_RISK_CHECK_SUMMARY_OUTPUT,
        help="Input risk-check summary CSV path.",
    )
    report_parser.add_argument(
        "--spy-regime",
        type=Path,
        default=DEFAULT_RISK_CHECK_SPY_REGIME_OUTPUT,
        help="Input SPY regime CSV path.",
    )
    report_parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR, help="Output figures directory.")
    report_parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_OUTPUT, help="Output markdown report path.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args(["download"] if len(sys.argv) == 1 else None)

    if args.command == "download":
        tickers = parse_tickers(args.tickers)
        prices = download_prices(tickers=tickers, start=args.start, end=args.end)
        save_prices(prices, args.output)
        print(f"Saved {len(prices):,} rows for {prices['ticker'].nunique()} tickers to {args.output}")
    elif args.command == "check-data":
        prices = load_prices(args.input)
        print(build_data_quality_report(prices, args.input))
    elif args.command == "build-factors":
        prices = load_prices(args.input)
        factors = build_factors(prices, benchmark_ticker=args.benchmark)
        save_factors(factors, args.output)
        factor_count = len(factors.columns) - 2
        print(f"Saved {len(factors):,} rows with {factor_count} factors to {args.output}")
    elif args.command == "build-targets":
        prices = load_prices(args.input)
        targets = build_targets(prices)
        save_targets(targets, args.output)
        target_count = len(targets.columns) - 2
        print(f"Saved {len(targets):,} rows with {target_count} targets to {args.output}")
    elif args.command == "build-dataset":
        factors = load_factors(args.factors)
        targets = load_targets(args.targets, target_column=args.target)
        exclude_tickers = parse_tickers(args.exclude_tickers)
        dataset = build_model_dataset(
            factors=factors,
            targets=targets,
            target_column=args.target,
            exclude_tickers=exclude_tickers,
        )
        save_model_dataset(dataset, args.output)
        print(
            f"Saved {len(dataset):,} modeling rows for {dataset['ticker'].nunique():,} tickers "
            f"to {args.output} using target {args.target}"
        )
    elif args.command == "factor-diagnostics":
        dataset = load_model_dataset(args.dataset, target_column=args.target)
        daily_ic = calculate_daily_rank_ic(
            dataset=dataset,
            target_column=args.target,
            factor_columns=FACTOR_COLUMNS,
            min_assets=args.min_assets,
        )
        diagnostics = summarize_daily_rank_ic(daily_ic)
        ic_by_year = build_ic_by_year(daily_ic)
        rolling_ic = build_rolling_ic(
            daily_ic,
            window=args.rolling_window,
            min_periods=args.rolling_min_periods,
        )
        factor_correlation = build_factor_correlation_matrix(
            dataset=dataset,
            factor_columns=FACTOR_COLUMNS,
            min_assets=args.min_assets,
        )
        quantile_returns = build_quantile_returns(
            dataset=dataset,
            target_column=args.target,
            factor_columns=FACTOR_COLUMNS,
            quantiles=args.quantiles,
            min_assets=args.min_assets,
        )

        save_report(diagnostics, args.output)
        save_report(daily_ic, args.daily_ic_output)
        save_report(ic_by_year, args.ic_by_year_output)
        save_report(rolling_ic, args.rolling_ic_output)
        save_report(factor_correlation, args.factor_correlation_output, include_index=True)
        save_report(quantile_returns, args.quantile_returns_output)

        print(f"Saved IC summary for {len(diagnostics):,} factors to {args.output}")
        print(f"Saved daily IC to {args.daily_ic_output}")
        print(f"Saved IC by year to {args.ic_by_year_output}")
        print(f"Saved rolling IC to {args.rolling_ic_output}")
        print(f"Saved factor correlation matrix to {args.factor_correlation_output}")
        print(f"Saved quantile returns to {args.quantile_returns_output}")
        print(diagnostics.to_string(index=False))
    elif args.command == "build-portfolio":
        dataset = load_portfolio_dataset(args.dataset, factor_column=args.factor, target_column=args.target)
        weights = build_long_short_weights(
            dataset=dataset,
            factor_column=args.factor,
            long_count=args.long_count,
            short_count=args.short_count,
            rebalance_every=args.rebalance_every,
            long_highest=not args.long_lowest,
            gross_exposure=args.gross_exposure,
            beta_neutral=args.beta_neutral,
        )
        save_weights(weights, args.output)
        print(
            f"Saved {len(weights):,} weight rows across {weights['date'].nunique():,} rebalances "
            f"to {args.output} using factor {args.factor}"
        )
    elif args.command == "backtest":
        dataset = load_backtest_dataset(args.dataset, target_column=args.target)
        weights = load_weights(args.weights)
        backtest = run_long_short_backtest(
            weights=weights,
            dataset=dataset,
            target_column=args.target,
            cost_bps=args.cost_bps,
        )
        summary = summarize_backtest(backtest, periods_per_year=args.periods_per_year)
        save_backtest(backtest, args.output)
        save_backtest_summary(summary, args.summary_output)
        print(f"Saved backtest returns to {args.output}")
        print(f"Saved backtest summary to {args.summary_output}")
        print(summary.to_string(index=False))
    elif args.command == "walk-forward":
        dataset = load_model_dataset(args.dataset, target_column=args.target)
        target_horizon = args.target_horizon if args.target_horizon is not None else infer_target_horizon(args.target)
        weights, selections = run_walk_forward_factor_selection(
            dataset=dataset,
            target_column=args.target,
            first_test_year=args.first_test_year,
            long_count=args.long_count,
            short_count=args.short_count,
            rebalance_every=args.rebalance_every,
            target_horizon=target_horizon,
            factor_columns=FACTOR_COLUMNS,
            selection_metric=args.selection_metric,
            min_assets=args.min_assets,
            min_ic_observations=args.min_ic_observations,
        )
        save_weights(weights, args.weights_output)
        save_walk_forward_selections(selections, args.selections_output)

        backtest = run_long_short_backtest(
            weights=weights,
            dataset=dataset,
            target_column=args.target,
            cost_bps=args.cost_bps,
        )
        summary = summarize_backtest(backtest, periods_per_year=args.periods_per_year)
        save_backtest(backtest, args.backtest_output)
        save_backtest_summary(summary, args.summary_output)

        print(f"Saved walk-forward weights to {args.weights_output}")
        print(f"Saved yearly factor selections to {args.selections_output}")
        print(f"Saved walk-forward backtest returns to {args.backtest_output}")
        print(f"Saved walk-forward backtest summary to {args.summary_output}")
        print(selections[["test_year", "selected_factor", "long_highest", "mean_ic", "t_stat", "training_end"]].to_string(index=False))
        print(summary.to_string(index=False))
    elif args.command == "factor-sweep":
        dataset = load_model_dataset(args.dataset, target_column=args.target)
        cost_bps_values = parse_float_list(args.cost_bps_list)
        sweep = run_factor_sweep(
            dataset=dataset,
            target_column=args.target,
            factor_columns=FACTOR_COLUMNS,
            cost_bps_values=cost_bps_values,
            long_count=args.long_count,
            short_count=args.short_count,
            rebalance_every=args.rebalance_every,
            start_date=args.start_date,
            end_date=args.end_date,
        )
        save_factor_sweep(sweep, args.output)
        print(f"Saved factor sweep with {len(sweep):,} rows to {args.output}")
        print(sweep.head(12).to_string(index=False))
    elif args.command == "risk-checks":
        dataset = load_model_dataset(args.dataset, target_column=args.target)
        benchmark_targets = load_benchmark_targets(
            input_path=args.targets,
            target_column=args.target,
            benchmark_ticker=args.benchmark,
        )
        target_horizon = args.target_horizon if args.target_horizon is not None else infer_target_horizon(args.target)
        summary, yearly, spy_regime = run_risk_checks(
            dataset=dataset,
            benchmark_targets=benchmark_targets,
            target_column=args.target,
            factor_column=args.factor,
            first_test_year=args.first_test_year,
            long_count=args.long_count,
            short_count=args.short_count,
            rebalance_every=args.rebalance_every,
            cost_bps=args.cost_bps,
            gross_exposure=args.gross_exposure,
            lower_gross_exposure=args.lower_gross_exposure,
            target_horizon=target_horizon,
            min_assets=args.min_assets,
            min_ic_observations=args.min_ic_observations,
        )
        save_risk_check_report(summary, args.summary_output)
        save_risk_check_report(yearly, args.yearly_output)
        save_risk_check_report(spy_regime, args.spy_regime_output)
        print(f"Saved risk-check summary to {args.summary_output}")
        print(f"Saved yearly risk checks to {args.yearly_output}")
        print(f"Saved SPY regime checks to {args.spy_regime_output}")
        print(summary.to_string(index=False))
    elif args.command == "make-report":
        figure_paths = make_report(
            fixed_backtest_path=args.fixed_backtest,
            walk_forward_backtest_path=args.walk_forward_backtest,
            factor_diagnostics_path=args.factor_diagnostics,
            rolling_ic_path=args.rolling_ic,
            factor_sweep_oos_path=args.factor_sweep_oos,
            risk_summary_path=args.risk_summary,
            spy_regime_path=args.spy_regime,
            figures_dir=args.figures_dir,
            output_path=args.output,
        )
        print(f"Saved report to {args.output}")
        for figure_path in figure_paths:
            print(f"Saved figure to {figure_path}")


if __name__ == "__main__":
    main()
