# Quant Alpha Research System

This project will be built in small steps:

1. Download and cache daily stock data.
2. Construct alpha factors from historical price and volume data.
3. Build forward-return targets without lookahead bias.
4. Train models that predict future returns from factors.
5. Form long-short portfolios from predictions.
6. Backtest with realistic assumptions: rebalancing, transaction costs, slippage, and turnover.
7. Evaluate returns, drawdowns, Sharpe ratio, hit rate, exposure, and factor stability.

## Project Structure

```text
main.py          Command-line interface.
qar/config.py   Default tickers, dates, paths, and shared column lists.
qar/data.py     Download, normalize, load, and save price data.
qar/dataset.py  Merge factors and targets into a modeling dataset.
qar/diagnostics.py Factor IC, stability, correlation, and quantile diagnostics.
qar/factors.py  Price, volume, trend, volatility, and market beta factors.
qar/portfolio.py Build long-short portfolio weights.
qar/backtest.py Backtest weights with costs, turnover, and summary metrics.
qar/quality.py  Data quality report logic.
qar/targets.py  Forward-return targets for modeling.
qar/walk_forward.py Walk-forward factor selection and out-of-sample testing.
```

## Step 1: Download Data

Use your existing finance environment:

```bash
source /home/shuan/finance_env/bin/activate
```

If you need to recreate the dependencies elsewhere:

```bash
pip install -r requirements.txt
```

Download a default large-cap universe:

```bash
python main.py download
```

Or run it directly through the environment:

```bash
/home/shuan/finance_env/bin/python main.py download
```

Download a custom universe:

```bash
python main.py download --tickers AAPL,MSFT,NVDA,AMZN --start 2018-01-01 --output data/prices.csv
```

The output is a normalized CSV with one row per date and ticker.

## Step 2: Check Data Quality

Run a quality report on the saved prices:

```bash
python main.py check-data --input data/prices.csv
```

The report checks row counts, ticker coverage, duplicate date/ticker rows, missing values, invalid prices, bad volume, and unusually large one-day returns.

## Step 3: Build Factors

Construct the first alpha factor set:

```bash
python main.py build-factors --input data/prices.csv --output data/factors.csv
```

The factor file contains:

```text
return_1d
momentum_20d
momentum_60d
momentum_120d
reversal_5d
volatility_20d
volatility_60d
volume_ratio_20d
dollar_volume_20d
price_to_sma_20
price_to_sma_60
market_beta_60d
```

Volume values at or below zero are treated as missing for volume-based factors. `SPY` is used as the default benchmark for `market_beta_60d`.

## Step 4: Build Targets

Construct forward-return targets:

```bash
python main.py build-targets --input data/prices.csv --output data/targets.csv
```

The target file contains:

```text
forward_return_1d
forward_return_5d
forward_return_20d
```

Each target uses `adj_close` and measures the return from the current row's date to a future trading date. The final rows for each ticker are blank where the future price is not available yet.

## Step 5: Build Modeling Dataset

Merge factors and targets into a clean modeling file:

```bash
python main.py build-dataset \
  --factors data/factors.csv \
  --targets data/targets.csv \
  --output data/model_dataset.csv \
  --target forward_return_5d
```

By default, `SPY` is excluded from the modeling universe because it is used as the benchmark. Rows with missing factors or missing target values are dropped.

## Step 6: Factor Diagnostics

Measure whether each factor is related to future returns:

```bash
python main.py factor-diagnostics \
  --dataset data/model_dataset.csv \
  --target forward_return_5d \
  --output reports/factor_diagnostics.csv
```

The report uses daily cross-sectional Spearman rank correlation, also called rank IC. Positive `mean_ic` means higher factor values tended to rank with higher future returns over the chosen target horizon.

This command also writes:

```text
reports/daily_ic.csv
reports/ic_by_year.csv
reports/rolling_ic.csv
reports/factor_correlation.csv
reports/quantile_returns.csv
```

The extra reports show daily IC observations, yearly IC stability, 252-day rolling IC, average cross-sectional factor rank correlations, and quintile forward-return spreads.

## Step 7: Build Portfolio Weights

Build a first equal-weight long-short portfolio from one factor:

```bash
python main.py build-portfolio \
  --dataset data/model_dataset.csv \
  --factor volatility_60d \
  --output data/weights.csv \
  --long-count 5 \
  --short-count 5 \
  --rebalance-every 5
```

The default construction longs the highest factor values and shorts the lowest factor values. Use `--long-lowest` for factors where lower values should be long.

## Step 8: Backtest

Backtest the weights using the matching forward-return target:

```bash
python main.py backtest \
  --dataset data/model_dataset.csv \
  --weights data/weights.csv \
  --target forward_return_5d \
  --output reports/backtest_returns.csv \
  --summary-output reports/backtest_summary.csv \
  --cost-bps 5
```

The backtest calculates gross return, net return, turnover, transaction cost, long and short leg returns, equity curve, Sharpe ratio, max drawdown, win rate, and exposure summaries.

## Step 9: Walk-Forward Factor Selection

Select the factor using only prior data, build out-of-sample weights, and backtest:

```bash
python main.py walk-forward \
  --dataset data/model_dataset.csv \
  --target forward_return_5d \
  --first-test-year 2021
```

For each test year, the command:

1. Uses only earlier data to compute factor IC.
2. Purges the last target-horizon training dates so forward returns do not leak into the test year.
3. Selects the factor with the largest absolute historical mean IC.
4. Longs the high factor side if mean IC is positive, or the low factor side if mean IC is negative.
5. Builds 5-day rebalance weights and runs a cost-aware backtest.

Outputs:

```text
data/walk_forward_weights.csv
reports/walk_forward_factor_selections.csv
reports/walk_forward_backtest_returns.csv
reports/walk_forward_backtest_summary.csv
```

## Step 10: Factor Sweep

Test every factor in both directions with multiple transaction-cost assumptions:

```bash
python main.py factor-sweep \
  --dataset data/model_dataset.csv \
  --target forward_return_5d \
  --output reports/factor_sweep.csv
```

Run the same sweep only on the out-of-sample period:

```bash
python main.py factor-sweep \
  --dataset data/model_dataset.csv \
  --target forward_return_5d \
  --output reports/factor_sweep_oos.csv \
  --start-date 2021-01-01
```

The sweep reports return metrics, turnover, cost sensitivity, and average portfolio exposures to beta, volatility, momentum, and dollar volume.

## Step 11: Risk Checks

Run focused risk-control checks before writing the report:

```bash
python main.py risk-checks \
  --dataset data/model_dataset.csv \
  --targets data/targets.csv \
  --target forward_return_5d \
  --factor volatility_60d \
  --first-test-year 2021
```

This compares:

```text
baseline volatility_60d portfolio
lower-gross volatility_60d portfolio
beta-neutral volatility_60d portfolio
clean-factor walk-forward selector excluding beta and volatility factors
```

Outputs:

```text
reports/risk_check_summary.csv
reports/risk_check_yearly.csv
reports/risk_check_spy_regime.csv
```

The beta-neutral test scales long and short legs to reduce market beta exposure, so it is not necessarily dollar-neutral.

## Step 12: Machine-Learning Model Comparison

The current machine-learning experiment predicts the cross-sectional rank of each stock's
`forward_return_20d` using the 12 factors listed above. The experiment uses 501 current
S&P 500 constituents, with data beginning in 2014 and an untouched test period from
2024-01-31 through 2026-07-10.

The evaluation is designed to reduce lookahead and model-selection bias:

1. Factor and target values are cross-sectionally standardized by date.
2. Twenty trading dates are purged between training and later evaluation periods.
3. Hyperparameters and training epochs are selected using only pre-2024 validation data.
4. Models are refitted on all eligible pre-test observations before test predictions are made.
5. Performance is measured using mean daily cross-sectional Spearman rank IC.
6. Newey-West t-statistics and 20-date block bootstrap intervals account for the strong
   autocorrelation caused by overlapping 20-day targets.

### Out-of-sample results

| Model | Inputs | Test mean IC | Newey-West t-stat | 95% block-bootstrap CI |
| --- | --- | ---: | ---: | ---: |
| Ridge | Current 12-factor snapshot | **0.0449** | 1.43 | `[-0.0153, 0.1065]` |
| Transformer | Trailing `20 x 12` factor sequence | 0.0298 | 1.11 | `[-0.0215, 0.0842]` |
| LightGBM | Current 12-factor snapshot | 0.0283 | 1.39 | `[-0.0099, 0.0702]` |
| LSTM | Trailing `20 x 12` factor sequence | 0.0231 | 1.09 | `[-0.0169, 0.0673]` |
| MLP, validation-IC selected | Current 12-factor snapshot | 0.0204 | 1.09 | `[-0.0133, 0.0602]` |

Ridge, LightGBM, and the reported MLP use 305,192 test rows. The sequence-model
comparison uses the 305,078 rows with a complete 20-date history for every model. On
that exactly matched sample, Ridge IC is 0.0446 and MLP IC is 0.0202; the interpretation
is unchanged.

### Model details and findings

- The MLP has two hidden layers (`32 -> 16`), ReLU activations, dropout, AdamW weight
  decay, and a Huber training loss. Choosing the epoch by validation IC improved test IC
  from 0.0164 to 0.0204, but the paired improvement was not statistically significant.
- A pre-test walk-forward search selected stronger MLP weight decay of `0.03` at epoch
  25. It produced test IC of 0.0137 versus 0.0166 for the independently retuned `0.0001`
  baseline. Stronger shrinkage therefore did not improve the held-out result.
- The LSTM is a one-layer, 32-hidden-unit model with 5,985 trainable parameters. Its
  pre-test stability rule selected epoch 1.
- The Transformer is one 32-dimensional, four-head encoder block with 9,697 trainable
  parameters. Its pre-test stability rule also selected epoch 1.
- On the matched test sample, LSTM minus MLP IC is `+0.0029` with Newey-West t-stat
  0.32. Transformer minus MLP IC is `+0.0096` with t-stat 0.60 and 95% block-bootstrap
  interval `[-0.0198, 0.0412]`. The sequence models beat the MLP numerically, but there
  is not convincing evidence that the improvement is persistent.
- The Transformer's advantage over the MLP is concentrated in 2025. Ridge has the
  highest IC in 2024, 2025, and the available part of 2026.
- A validation-selected Ridge-LightGBM blend did not improve the test result: blend IC
  was 0.0447 versus Ridge IC of 0.0449. LightGBM trained on Ridge residuals received zero
  validation-selected weight.
- There are 612 nominal daily IC observations, but overlapping targets reduce their
  effective information to roughly 35-48 independent observations. None of the
  individual model IC block-bootstrap intervals excludes zero at the 95% level.

The main conclusion is that greater model capacity has not beaten the stable linear
Ridge relationship in this factor set. Many inputs already summarize temporal behavior,
including 20/60/120-day momentum, rolling volatility, and moving averages. LSTM and
Transformer histories can therefore learn redundant and regime-sensitive patterns rather
than genuinely new signal.

Run the main model experiments with:

```bash
/home/shuan/finance_env/bin/python lightgbm_ic.py
/home/shuan/finance_env/bin/python mlp_regularization_tuning.py
/home/shuan/finance_env/bin/python sequence_models_ic.py
```

Important result files:

```text
reports/sp500_current_robust_ic_summary.csv
reports/sp500_current_mlp_ic_tuned_robust_summary.csv
reports/sp500_current_mlp_weight_decay_robust_summary.csv
reports/sp500_current_sequence_model_robust_summary.csv
reports/sp500_current_sequence_model_paired_comparisons.csv
reports/sp500_current_ridge_lightgbm_blend_summary.csv
```

The S&P 500 universe contains current constituents rather than point-in-time membership.
These results therefore contain survivorship bias and should be treated as research
diagnostics, not as a production trading backtest.
