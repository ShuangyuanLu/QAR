from __future__ import annotations

from pathlib import Path


DEFAULT_TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "JPM",
    "BAC",
    "GS",
    "MS",
    "UNH",
    "JNJ",
    "LLY",
    "PFE",
    "XOM",
    "CVX",
    "WMT",
    "COST",
    "HD",
    "MCD",
    "KO",
    "PEP",
    "NFLX",
    "ADBE",
    "CRM",
    "ORCL",
    "AMD",
    "INTC",
    "QCOM",
    "SPY",
]

DEFAULT_START = "2015-01-01"
DEFAULT_OUTPUT = Path("data/prices.csv")
DEFAULT_FACTORS_OUTPUT = Path("data/factors.csv")
DEFAULT_TARGETS_OUTPUT = Path("data/targets.csv")
DEFAULT_DATASET_OUTPUT = Path("data/model_dataset.csv")
DEFAULT_DIAGNOSTICS_OUTPUT = Path("reports/factor_diagnostics.csv")
DEFAULT_DAILY_IC_OUTPUT = Path("reports/daily_ic.csv")
DEFAULT_IC_BY_YEAR_OUTPUT = Path("reports/ic_by_year.csv")
DEFAULT_ROLLING_IC_OUTPUT = Path("reports/rolling_ic.csv")
DEFAULT_FACTOR_CORRELATION_OUTPUT = Path("reports/factor_correlation.csv")
DEFAULT_QUANTILE_RETURNS_OUTPUT = Path("reports/quantile_returns.csv")
DEFAULT_WEIGHTS_OUTPUT = Path("data/weights.csv")
DEFAULT_BACKTEST_OUTPUT = Path("reports/backtest_returns.csv")
DEFAULT_BACKTEST_SUMMARY_OUTPUT = Path("reports/backtest_summary.csv")
DEFAULT_WALK_FORWARD_WEIGHTS_OUTPUT = Path("data/walk_forward_weights.csv")
DEFAULT_WALK_FORWARD_SELECTIONS_OUTPUT = Path("reports/walk_forward_factor_selections.csv")
DEFAULT_WALK_FORWARD_BACKTEST_OUTPUT = Path("reports/walk_forward_backtest_returns.csv")
DEFAULT_WALK_FORWARD_BACKTEST_SUMMARY_OUTPUT = Path("reports/walk_forward_backtest_summary.csv")
DEFAULT_FACTOR_SWEEP_OUTPUT = Path("reports/factor_sweep.csv")
DEFAULT_RISK_CHECK_SUMMARY_OUTPUT = Path("reports/risk_check_summary.csv")
DEFAULT_RISK_CHECK_YEARLY_OUTPUT = Path("reports/risk_check_yearly.csv")
DEFAULT_RISK_CHECK_SPY_REGIME_OUTPUT = Path("reports/risk_check_spy_regime.csv")
DEFAULT_REPORT_OUTPUT = Path("reports/research_report.md")
DEFAULT_FIGURES_DIR = Path("reports/figures")
DEFAULT_MODEL_TARGET = "forward_return_5d"
DEFAULT_PORTFOLIO_FACTOR = "volatility_60d"
DEFAULT_LONG_COUNT = 5
DEFAULT_SHORT_COUNT = 5
DEFAULT_REBALANCE_EVERY = 5
DEFAULT_COST_BPS = 5.0
DEFAULT_PERIODS_PER_YEAR = 252 / DEFAULT_REBALANCE_EVERY
DEFAULT_WALK_FORWARD_FIRST_TEST_YEAR = 2021
DEFAULT_MIN_IC_OBSERVATIONS = 60

REQUIRED_PRICE_COLUMNS = ["date", "open", "high", "low", "close", "adj_close", "volume", "ticker"]
PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close"]
