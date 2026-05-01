# Quant Alpha Research Report

## Executive Summary

The research pipeline downloads prices, builds factors, creates forward-return targets, runs factor diagnostics, constructs long-short portfolios, and evaluates performance with transaction costs.

The strongest simple rules are high-volatility/high-beta portfolios. Out-of-sample and risk-control checks show that performance is largely explained by market-risk exposure rather than clean stock-selection alpha. The current strategy is useful as a research prototype, but it is not deployment-ready.

## Data And Setup

- Universe: 30 U.S. large-cap stocks after excluding SPY from the tradable universe.
- Benchmark: SPY, used for beta and market-regime diagnostics.
- Main target: `forward_return_5d`.
- Rebalance frequency: every 5 trading days.
- Base portfolio: long 5 stocks, short 5 stocks.
- Transaction cost assumption: 5 bps per turnover.

## Factor Diagnostics

| factor | mean_ic | t_stat | positive_rate | observations |
| --- | --- | --- | --- | --- |
| volatility_60d | 0.0331 | 4.8347 | 0.5432 | 2721 |
| volatility_20d | 0.0291 | 4.5339 | 0.5314 | 2721 |
| momentum_120d | 0.0223 | 3.6857 | 0.5424 | 2721 |
| market_beta_60d | 0.0216 | 2.9110 | 0.5200 | 2721 |
| dollar_volume_20d | 0.0169 | 2.9769 | 0.5285 | 2721 |
| momentum_60d | 0.0164 | 2.8660 | 0.5296 | 2721 |
| price_to_sma_60 | 0.0091 | 1.6177 | 0.5141 | 2721 |
| momentum_20d | 0.0043 | 0.8089 | 0.5263 | 2721 |

![IC Summary](figures/ic_summary.png)

![Rolling IC](figures/rolling_ic.png)

## Portfolio Results

![Equity Curves](figures/equity_curves.png)

![Drawdowns](figures/drawdowns.png)

## Out-Of-Sample Factor Sweep

| factor | direction | cost_bps | net_sharpe | net_annualized_return | max_drawdown |
| --- | --- | --- | --- | --- | --- |
| volatility_60d | long_high | 5.0000 | 0.7479 | 0.2357 | -0.5244 |
| market_beta_60d | long_high | 5.0000 | 0.5952 | 0.1686 | -0.5305 |
| volatility_20d | long_high | 5.0000 | 0.5556 | 0.1416 | -0.5507 |
| return_1d | long_low | 5.0000 | 0.3375 | 0.0563 | -0.3921 |
| price_to_sma_20 | long_high | 5.0000 | 0.2594 | 0.0339 | -0.5619 |
| reversal_5d | long_low | 5.0000 | 0.2343 | 0.0277 | -0.3955 |
| momentum_20d | long_high | 5.0000 | 0.1955 | 0.0161 | -0.4438 |
| momentum_120d | long_high | 5.0000 | 0.1634 | 0.0042 | -0.3323 |

![OOS Factor Sweep](figures/factor_sweep_oos.png)

## Risk Checks

| scenario | net_sharpe | net_annualized_return | max_drawdown | average_market_beta_60d_exposure |
| --- | --- | --- | --- | --- |
| volatility_60d_baseline_gross_2 | 0.7479 | 0.2357 | -0.5244 | 1.4830 |
| volatility_60d_lower_gross_1 | 0.7479 | 0.1319 | -0.2866 | 0.7415 |
| volatility_60d_beta_neutral_gross_2 | 0.1862 | 0.0160 | -0.2952 | 0.0654 |
| clean_factor_walk_forward | -0.4584 | -0.1694 | -0.7029 | 0.5682 |

The beta-neutral version reduces market beta exposure substantially, but its net annualized return drops sharply. This supports the conclusion that the baseline strategy is mostly a risk-on/high-beta trade.

![SPY Regime](figures/spy_regime.png)

## SPY Regime Summary

| scenario | regime | net_sharpe | net_annualized_return | win_rate |
| --- | --- | --- | --- | --- |
| clean_factor_walk_forward | spy_down | -2.6805 | -0.5753 | 0.3429 |
| clean_factor_walk_forward | spy_up | 1.0116 | 0.2863 | 0.5839 |
| volatility_60d_baseline_gross_2 | spy_down | -4.3334 | -0.7747 | 0.2286 |
| volatility_60d_baseline_gross_2 | spy_up | 4.2365 | 2.7490 | 0.7205 |
| volatility_60d_beta_neutral_gross_2 | spy_down | 0.1141 | -0.0043 | 0.4667 |
| volatility_60d_beta_neutral_gross_2 | spy_up | 0.2407 | 0.0295 | 0.5466 |
| volatility_60d_lower_gross_1 | spy_down | -4.3334 | -0.5158 | 0.2286 |
| volatility_60d_lower_gross_1 | spy_up | 4.2365 | 0.9694 | 0.7205 |

## Conclusion

The current simple factor set does not yet produce robust clean alpha. The best apparent signal is high-volatility/high-beta exposure, which performs well in SPY-up regimes and poorly in SPY-down regimes. A defensible next research step is beta-neutral or sector-neutral factor construction, followed by another walk-forward test.
