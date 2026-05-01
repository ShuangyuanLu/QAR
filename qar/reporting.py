from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path("reports/.matplotlib")))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_report(
    fixed_backtest_path: Path,
    walk_forward_backtest_path: Path,
    factor_diagnostics_path: Path,
    rolling_ic_path: Path,
    factor_sweep_oos_path: Path,
    risk_summary_path: Path,
    spy_regime_path: Path,
    figures_dir: Path,
    output_path: Path,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_paths = [
        plot_equity_curves(fixed_backtest_path, walk_forward_backtest_path, figures_dir / "equity_curves.png"),
        plot_drawdowns(fixed_backtest_path, walk_forward_backtest_path, figures_dir / "drawdowns.png"),
        plot_ic_summary(factor_diagnostics_path, figures_dir / "ic_summary.png"),
        plot_rolling_ic(rolling_ic_path, figures_dir / "rolling_ic.png"),
        plot_factor_sweep_oos(factor_sweep_oos_path, figures_dir / "factor_sweep_oos.png"),
        plot_spy_regime(spy_regime_path, figures_dir / "spy_regime.png"),
    ]
    write_report(
        output_path=output_path,
        figure_paths=figure_paths,
        factor_diagnostics_path=factor_diagnostics_path,
        risk_summary_path=risk_summary_path,
        spy_regime_path=spy_regime_path,
        factor_sweep_oos_path=factor_sweep_oos_path,
    )
    return figure_paths


def plot_equity_curves(fixed_backtest_path: Path, walk_forward_backtest_path: Path, output_path: Path) -> Path:
    fixed = pd.read_csv(fixed_backtest_path, parse_dates=["date"])
    walk_forward = pd.read_csv(walk_forward_backtest_path, parse_dates=["date"])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(fixed["date"], fixed["net_equity"], label="Fixed factor")
    ax.plot(walk_forward["date"], walk_forward["net_equity"], label="Walk-forward")
    style_axis(ax, "Net Equity Curve", "Date", "Growth of $1")
    ax.legend()
    return save_figure(fig, output_path)


def plot_drawdowns(fixed_backtest_path: Path, walk_forward_backtest_path: Path, output_path: Path) -> Path:
    fixed = pd.read_csv(fixed_backtest_path, parse_dates=["date"])
    walk_forward = pd.read_csv(walk_forward_backtest_path, parse_dates=["date"])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(fixed["date"], calculate_drawdown(fixed["net_equity"]), label="Fixed factor")
    ax.plot(walk_forward["date"], calculate_drawdown(walk_forward["net_equity"]), label="Walk-forward")
    style_axis(ax, "Net Drawdown", "Date", "Drawdown")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.legend()
    return save_figure(fig, output_path)


def plot_ic_summary(factor_diagnostics_path: Path, output_path: Path) -> Path:
    diagnostics = pd.read_csv(factor_diagnostics_path).sort_values("mean_ic", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#b94a48" if value < 0 else "#2f6f9f" for value in diagnostics["mean_ic"]]
    ax.barh(diagnostics["factor"], diagnostics["mean_ic"], color=colors)
    ax.axvline(0, color="#333333", linewidth=1)
    style_axis(ax, "Mean Rank IC by Factor", "Mean IC", "Factor")
    return save_figure(fig, output_path)


def plot_rolling_ic(rolling_ic_path: Path, output_path: Path) -> Path:
    rolling_ic = pd.read_csv(rolling_ic_path, parse_dates=["date"])
    selected_factors = ["volatility_60d", "momentum_120d", "market_beta_60d"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for factor in selected_factors:
        factor_values = rolling_ic.loc[rolling_ic["factor"].eq(factor)]
        if not factor_values.empty:
            ax.plot(factor_values["date"], factor_values["rolling_mean_ic"], label=factor)
    ax.axhline(0, color="#333333", linewidth=1)
    style_axis(ax, "Rolling 252-Day Mean IC", "Date", "Rolling mean IC")
    ax.legend()
    return save_figure(fig, output_path)


def plot_factor_sweep_oos(factor_sweep_oos_path: Path, output_path: Path) -> Path:
    sweep = pd.read_csv(factor_sweep_oos_path)
    sweep = sweep.loc[sweep["cost_bps"].eq(5)].sort_values("net_sharpe", ascending=False).head(10)
    sweep = sweep.sort_values("net_sharpe", ascending=True)
    labels = sweep["factor"] + " / " + sweep["direction"]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(labels, sweep["net_sharpe"], color="#2f6f9f")
    ax.axvline(0, color="#333333", linewidth=1)
    style_axis(ax, "Top OOS Factor Sweep Results at 5 bps", "Net Sharpe", "Factor / direction")
    return save_figure(fig, output_path)


def plot_spy_regime(spy_regime_path: Path, output_path: Path) -> Path:
    regimes = pd.read_csv(spy_regime_path)
    pivot = regimes.pivot(index="scenario", columns="regime", values="net_annualized_return").fillna(0)
    pivot = pivot.loc[:, [column for column in ["spy_down", "spy_up"] if column in pivot.columns]]

    fig, ax = plt.subplots(figsize=(11, 6))
    pivot.plot(kind="bar", ax=ax, color=["#b94a48", "#2f6f9f"])
    style_axis(ax, "Net Annualized Return by SPY Regime", "Scenario", "Net annualized return")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.legend(title="Regime")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return save_figure(fig, output_path)


def write_report(
    output_path: Path,
    figure_paths: list[Path],
    factor_diagnostics_path: Path,
    risk_summary_path: Path,
    spy_regime_path: Path,
    factor_sweep_oos_path: Path,
) -> None:
    factor_diagnostics = pd.read_csv(factor_diagnostics_path).sort_values("mean_ic", ascending=False)
    risk_summary = pd.read_csv(risk_summary_path).sort_values("net_sharpe", ascending=False)
    spy_regime = pd.read_csv(spy_regime_path)
    factor_sweep_oos = pd.read_csv(factor_sweep_oos_path)
    factor_sweep_oos = factor_sweep_oos.loc[factor_sweep_oos["cost_bps"].eq(5)].sort_values("net_sharpe", ascending=False)

    figure_map = {path.stem: path for path in figure_paths}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = [
        "# Quant Alpha Research Report",
        "",
        "## Executive Summary",
        "",
        "The research pipeline downloads prices, builds factors, creates forward-return targets, runs factor diagnostics, constructs long-short portfolios, and evaluates performance with transaction costs.",
        "",
        "The strongest simple rules are high-volatility/high-beta portfolios. Out-of-sample and risk-control checks show that performance is largely explained by market-risk exposure rather than clean stock-selection alpha. The current strategy is useful as a research prototype, but it is not deployment-ready.",
        "",
        "## Data And Setup",
        "",
        "- Universe: 30 U.S. large-cap stocks after excluding SPY from the tradable universe.",
        "- Benchmark: SPY, used for beta and market-regime diagnostics.",
        "- Main target: `forward_return_5d`.",
        "- Rebalance frequency: every 5 trading days.",
        "- Base portfolio: long 5 stocks, short 5 stocks.",
        "- Transaction cost assumption: 5 bps per turnover.",
        "",
        "## Factor Diagnostics",
        "",
        markdown_table(
            factor_diagnostics[
                ["factor", "mean_ic", "t_stat", "positive_rate", "observations"]
            ].head(8),
            float_format="{:.4f}",
        ),
        "",
        f"![IC Summary]({relative_path(output_path, figure_map['ic_summary'])})",
        "",
        f"![Rolling IC]({relative_path(output_path, figure_map['rolling_ic'])})",
        "",
        "## Portfolio Results",
        "",
        f"![Equity Curves]({relative_path(output_path, figure_map['equity_curves'])})",
        "",
        f"![Drawdowns]({relative_path(output_path, figure_map['drawdowns'])})",
        "",
        "## Out-Of-Sample Factor Sweep",
        "",
        markdown_table(
            factor_sweep_oos[
                ["factor", "direction", "cost_bps", "net_sharpe", "net_annualized_return", "max_drawdown"]
            ].head(8),
            float_format="{:.4f}",
        ),
        "",
        f"![OOS Factor Sweep]({relative_path(output_path, figure_map['factor_sweep_oos'])})",
        "",
        "## Risk Checks",
        "",
        markdown_table(
            risk_summary[
                [
                    "scenario",
                    "net_sharpe",
                    "net_annualized_return",
                    "max_drawdown",
                    "average_market_beta_60d_exposure",
                ]
            ],
            float_format="{:.4f}",
        ),
        "",
        "The beta-neutral version reduces market beta exposure substantially, but its net annualized return drops sharply. This supports the conclusion that the baseline strategy is mostly a risk-on/high-beta trade.",
        "",
        f"![SPY Regime]({relative_path(output_path, figure_map['spy_regime'])})",
        "",
        "## SPY Regime Summary",
        "",
        markdown_table(
            spy_regime[
                ["scenario", "regime", "net_sharpe", "net_annualized_return", "win_rate"]
            ],
            float_format="{:.4f}",
        ),
        "",
        "## Conclusion",
        "",
        "The current simple factor set does not yet produce robust clean alpha. The best apparent signal is high-volatility/high-beta exposure, which performs well in SPY-up regimes and poorly in SPY-down regimes. A defensible next research step is beta-neutral or sector-neutral factor construction, followed by another walk-forward test.",
        "",
    ]
    output_path.write_text("\n".join(content), encoding="utf-8")


def calculate_drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def style_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def save_figure(fig: plt.Figure, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def markdown_table(frame: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(lambda value: "" if pd.isna(value) else float_format.format(value))

    headers = list(formatted.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in formatted.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def relative_path(source_file: Path, target_file: Path) -> str:
    return os.path.relpath(target_file, start=source_file.parent)
