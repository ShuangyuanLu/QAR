from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from mlp_ic import calculate_daily_ic, prepare_dataset, split_dataset
from qar.factors import FACTOR_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate autocorrelation-robust inference for daily cross-sectional IC."
    )
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/sp500_current/model_dataset_20d.csv.gz")
    )
    parser.add_argument("--targets", type=Path, default=Path("data/sp500_current/targets.csv.gz"))
    parser.add_argument("--target", default="forward_return_20d")
    parser.add_argument("--test-start", default="2024-01-31")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--purge-days", type=int, default=20)
    parser.add_argument("--validation-days", type=int, default=252)
    parser.add_argument("--validation-purge-days", type=int, default=20)
    parser.add_argument("--ridge-alpha", type=float, default=16_000_000)
    parser.add_argument(
        "--lightgbm-predictions",
        type=Path,
        default=Path("reports/sp500_current_lightgbm_20d_predictions.csv.gz"),
    )
    parser.add_argument(
        "--mlp-predictions",
        type=Path,
        default=Path("reports/sp500_current_mlp_20d_predictions.csv.gz"),
    )
    parser.add_argument("--hac-lags", type=int, default=20)
    parser.add_argument("--block-length", type=int, default=20)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("reports/sp500_current_robust_ic_summary.csv"),
    )
    parser.add_argument(
        "--daily-ic-output",
        type=Path,
        default=Path("reports/sp500_current_daily_model_ic.csv.gz"),
    )
    parser.add_argument(
        "--autocorrelation-output",
        type=Path,
        default=Path("reports/sp500_current_ic_autocorrelation.csv"),
    )
    return parser.parse_args()


def load_external_predictions(path: Path, model_name: str, target: str) -> pd.DataFrame:
    predictions = pd.read_csv(path, parse_dates=["date"])
    required = ["date", "ticker", "prediction"]
    missing = [column for column in required if column not in predictions.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    if target not in predictions.columns:
        if "actual_return" not in predictions.columns:
            raise ValueError(f"{path} has neither {target} nor actual_return.")
        predictions[target] = predictions["actual_return"]
    predictions = predictions.loc[:, ["date", "ticker", target, "prediction"]].copy()
    predictions["model"] = model_name
    return predictions


def reconstruct_ridge_predictions(args: argparse.Namespace) -> pd.DataFrame:
    dataset = prepare_dataset(args.dataset, args.targets, args.target)
    _, _, full_train, test = split_dataset(
        dataset,
        test_start=pd.Timestamp(args.test_start),
        test_end=pd.Timestamp(args.test_end) if args.test_end else None,
        purge_days=args.purge_days,
        validation_days=args.validation_days,
        validation_purge_days=args.validation_purge_days,
    )
    model = Ridge(alpha=args.ridge_alpha)
    model.fit(full_train[FACTOR_COLUMNS], full_train["target_zscore"])
    predictions = test.loc[:, ["date", "ticker", args.target]].copy()
    predictions["prediction"] = model.predict(test[FACTOR_COLUMNS])
    predictions["model"] = "ridge"
    return predictions


def autocorrelations(values: np.ndarray, max_lag: int) -> np.ndarray:
    series = pd.Series(values)
    return np.array([series.autocorr(lag=lag) for lag in range(1, max_lag + 1)])


def effective_sample_size(values: np.ndarray, max_lag: int) -> tuple[float, float]:
    correlations = autocorrelations(values, max_lag)
    n = len(values)
    finite_sample_weights = 1 - np.arange(1, max_lag + 1) / n
    variance_inflation = 1 + 2 * np.sum(finite_sample_weights * correlations)
    if not np.isfinite(variance_inflation) or variance_inflation <= 0:
        return float("nan"), variance_inflation
    effective_n = n / variance_inflation
    return min(float(n), max(1.0, effective_n)), variance_inflation


def newey_west_standard_error(values: np.ndarray, max_lag: int) -> float:
    centered = values - values.mean()
    n = len(values)
    gamma_zero = np.dot(centered, centered) / n
    long_run_variance = gamma_zero
    for lag in range(1, max_lag + 1):
        covariance = np.dot(centered[lag:], centered[:-lag]) / n
        bartlett_weight = 1 - lag / (max_lag + 1)
        long_run_variance += 2 * bartlett_weight * covariance
    return math.sqrt(max(long_run_variance, 0.0) / n)


def circular_block_bootstrap(
    values: np.ndarray,
    block_length: int,
    samples: int,
    seed: int,
) -> np.ndarray:
    if block_length <= 0 or block_length > len(values):
        raise ValueError("block-length must be between 1 and the IC observation count.")
    rng = np.random.default_rng(seed)
    n = len(values)
    block_count = math.ceil(n / block_length)
    offsets = np.arange(block_length)
    means = np.empty(samples)
    for sample in range(samples):
        starts = rng.integers(0, n, size=block_count)
        indices = (starts[:, None] + offsets[None, :]) % n
        means[sample] = values[indices.ravel()[:n]].mean()
    return means


def nonoverlapping_sensitivity(values: np.ndarray, horizon: int) -> dict[str, float]:
    means = []
    t_stats = []
    counts = []
    for offset in range(horizon):
        sample = values[offset::horizon]
        if len(sample) < 2:
            continue
        standard_error = sample.std(ddof=1) / math.sqrt(len(sample))
        means.append(sample.mean())
        t_stats.append(sample.mean() / standard_error if standard_error > 0 else np.nan)
        counts.append(len(sample))
    return {
        "nonoverlap_observations_min": min(counts),
        "nonoverlap_observations_max": max(counts),
        "nonoverlap_mean_ic_median": float(np.median(means)),
        "nonoverlap_mean_ic_min": float(np.min(means)),
        "nonoverlap_mean_ic_max": float(np.max(means)),
        "nonoverlap_t_stat_median": float(np.nanmedian(t_stats)),
        "nonoverlap_t_stat_min": float(np.nanmin(t_stats)),
        "nonoverlap_t_stat_max": float(np.nanmax(t_stats)),
    }


def robust_summary(
    daily_ic: pd.DataFrame,
    model_name: str,
    hac_lags: int,
    block_length: int,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, object]:
    values = daily_ic["ic"].to_numpy(dtype=float)
    n = len(values)
    standard_deviation = values.std(ddof=1)
    naive_standard_error = standard_deviation / math.sqrt(n)
    hac_standard_error = newey_west_standard_error(values, hac_lags)
    effective_n, variance_inflation = effective_sample_size(values, hac_lags)
    bootstrap_means = circular_block_bootstrap(values, block_length, bootstrap_samples, seed)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    record: dict[str, object] = {
        "model": model_name,
        "start": daily_ic["date"].min(),
        "end": daily_ic["date"].max(),
        "nominal_observations": n,
        "mean_ic": values.mean(),
        "median_ic": np.median(values),
        "ic_std": standard_deviation,
        "ic_q05": np.quantile(values, 0.05),
        "ic_q25": np.quantile(values, 0.25),
        "ic_q75": np.quantile(values, 0.75),
        "ic_q95": np.quantile(values, 0.95),
        "positive_rate": np.mean(values > 0),
        "lag_1_autocorrelation": pd.Series(values).autocorr(lag=1),
        "hac_lags": hac_lags,
        "variance_inflation_20_lags": variance_inflation,
        "effective_observations_20_lags": effective_n,
        "naive_standard_error": naive_standard_error,
        "naive_t_stat": values.mean() / naive_standard_error,
        "newey_west_standard_error": hac_standard_error,
        "newey_west_t_stat": values.mean() / hac_standard_error,
        "block_length": block_length,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_ci_2_5": lower,
        "bootstrap_ci_97_5": upper,
        "bootstrap_probability_mean_positive": np.mean(bootstrap_means > 0),
    }
    record.update(nonoverlapping_sensitivity(values, block_length))
    return record


def main() -> None:
    args = parse_args()
    prediction_frames = [
        reconstruct_ridge_predictions(args),
        load_external_predictions(args.lightgbm_predictions, "lightgbm", args.target),
        load_external_predictions(args.mlp_predictions, "mlp", args.target),
    ]
    common_keys = prediction_frames[0].loc[:, ["date", "ticker"]]
    for frame in prediction_frames[1:]:
        common_keys = common_keys.merge(frame.loc[:, ["date", "ticker"]], on=["date", "ticker"])
    common_keys = common_keys.drop_duplicates()

    daily_frames = []
    summary_records = []
    autocorrelation_records = []
    for predictions in prediction_frames:
        model_name = str(predictions["model"].iloc[0])
        matched = common_keys.merge(predictions, on=["date", "ticker"], validate="one_to_one")
        daily_ic = calculate_daily_ic(matched, "prediction", args.target)
        daily_ic["model"] = model_name
        daily_frames.append(daily_ic)
        summary_records.append(
            robust_summary(
                daily_ic,
                model_name,
                args.hac_lags,
                args.block_length,
                args.bootstrap_samples,
                args.seed,
            )
        )
        for lag, correlation in enumerate(
            autocorrelations(daily_ic["ic"].to_numpy(), args.hac_lags), start=1
        ):
            autocorrelation_records.append(
                {"model": model_name, "lag": lag, "autocorrelation": correlation}
            )

    daily_output = pd.concat(daily_frames, ignore_index=True)
    summary = pd.DataFrame.from_records(summary_records)
    autocorrelation = pd.DataFrame.from_records(autocorrelation_records)
    for path in [args.summary_output, args.daily_ic_output, args.autocorrelation_output]:
        path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_output, index=False)
    daily_output.to_csv(args.daily_ic_output, index=False, compression="infer")
    autocorrelation.to_csv(args.autocorrelation_output, index=False)

    print("\nAutocorrelation-robust IC inference:")
    print(
        summary.loc[
            :,
            [
                "model",
                "nominal_observations",
                "effective_observations_20_lags",
                "mean_ic",
                "lag_1_autocorrelation",
                "naive_t_stat",
                "newey_west_t_stat",
                "bootstrap_ci_2_5",
                "bootstrap_ci_97_5",
            ],
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print(f"\nSaved robust summary to {args.summary_output}")
    print(f"Saved daily IC series to {args.daily_ic_output}")
    print(f"Saved IC autocorrelations to {args.autocorrelation_output}")


if __name__ == "__main__":
    main()
