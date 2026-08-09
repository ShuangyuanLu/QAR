from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

from mlp_ic import calculate_daily_ic, prepare_dataset, split_dataset, summarize_ic
from qar.factors import FACTOR_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LightGBM on factor snapshots and report leakage-safe daily rank IC."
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
    parser.add_argument("--trees", type=int, default=2_000)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--min-child-samples", type=int, default=500)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--ridge-alpha", type=float, default=16_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("reports/sp500_current_lightgbm_20d_predictions.csv.gz"),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("reports/sp500_current_lightgbm_20d_ic_summary.csv"),
    )
    parser.add_argument(
        "--importance-output",
        type=Path,
        default=Path("reports/sp500_current_lightgbm_20d_feature_importance.csv"),
    )
    return parser.parse_args()


def model_parameters(args: argparse.Namespace, trees: int) -> dict[str, object]:
    return {
        "objective": "regression_l2",
        "n_estimators": trees,
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "max_depth": 4,
        "min_child_samples": args.min_child_samples,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "random_state": args.seed,
        "n_jobs": -1,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }


def scored_frame(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    target: str,
    model_name: str,
    scope: str,
) -> pd.DataFrame:
    scored = frame.loc[:, ["date", "ticker", target, "target_zscore"]].copy()
    scored["prediction"] = predictions
    scored["model"] = model_name
    scored["scope"] = scope
    return scored


def add_summary(
    records: list[dict[str, object]],
    scored: pd.DataFrame,
    target: str,
    model_name: str,
    scope: str,
) -> None:
    daily_ic = calculate_daily_ic(scored, "prediction", target)
    record = summarize_ic(daily_ic, model_name, scope)
    target_values = scored["target_zscore"].to_numpy()
    predictions = scored["prediction"].to_numpy()
    record["zscore_rmse"] = np.sqrt(mean_squared_error(target_values, predictions))
    records.append(record)


def main() -> None:
    args = parse_args()
    dataset = prepare_dataset(args.dataset, args.targets, args.target)
    fit, validation, full_train, test = split_dataset(
        dataset,
        test_start=pd.Timestamp(args.test_start),
        test_end=pd.Timestamp(args.test_end) if args.test_end else None,
        purge_days=args.purge_days,
        validation_days=args.validation_days,
        validation_purge_days=args.validation_purge_days,
    )
    print(
        f"Early-stop fit: {fit['date'].min().date()} to {fit['date'].max().date()} "
        f"({len(fit):,} rows)"
    )
    print(
        f"Validation: {validation['date'].min().date()} to {validation['date'].max().date()} "
        f"({len(validation):,} rows)"
    )
    print(
        f"Full refit: {full_train['date'].min().date()} to {full_train['date'].max().date()} "
        f"({len(full_train):,} rows)"
    )
    print(f"Test: {test['date'].min().date()} to {test['date'].max().date()} ({len(test):,} rows)")

    selection_model = lgb.LGBMRegressor(**model_parameters(args, args.trees))
    selection_model.fit(
        fit[FACTOR_COLUMNS],
        fit["target_zscore"],
        eval_set=[(validation[FACTOR_COLUMNS], validation["target_zscore"])],
        eval_metric="l2",
        callbacks=[
            lgb.early_stopping(args.early_stopping_rounds, verbose=True),
            lgb.log_evaluation(period=50),
        ],
    )
    best_iteration = selection_model.best_iteration_
    if not best_iteration:
        best_iteration = args.trees
    print(f"Selected trees: {best_iteration}")

    final_model = lgb.LGBMRegressor(**model_parameters(args, best_iteration))
    final_model.fit(full_train[FACTOR_COLUMNS], full_train["target_zscore"])

    samples = [
        scored_frame(
            fit,
            selection_model.predict(fit[FACTOR_COLUMNS], num_iteration=best_iteration),
            args.target,
            "lightgbm",
            "selection_train",
        ),
        scored_frame(
            validation,
            selection_model.predict(validation[FACTOR_COLUMNS], num_iteration=best_iteration),
            args.target,
            "lightgbm",
            "validation",
        ),
        scored_frame(
            full_train,
            final_model.predict(full_train[FACTOR_COLUMNS]),
            args.target,
            "lightgbm",
            "final_train",
        ),
        scored_frame(
            test,
            final_model.predict(test[FACTOR_COLUMNS]),
            args.target,
            "lightgbm",
            "test",
        ),
    ]

    ridge = Ridge(alpha=args.ridge_alpha)
    ridge.fit(full_train[FACTOR_COLUMNS], full_train["target_zscore"])
    ridge_train = scored_frame(
        full_train,
        ridge.predict(full_train[FACTOR_COLUMNS]),
        args.target,
        "ridge",
        "final_train",
    )
    ridge_test = scored_frame(
        test, ridge.predict(test[FACTOR_COLUMNS]), args.target, "ridge", "test"
    )

    records: list[dict[str, object]] = []
    for sample in [*samples, ridge_train, ridge_test]:
        model_name = str(sample["model"].iloc[0])
        scope = str(sample["scope"].iloc[0])
        add_summary(records, sample, args.target, model_name, scope)
        if model_name == "lightgbm" and scope == "test":
            for year, year_sample in sample.groupby(sample["date"].dt.year, sort=True):
                add_summary(records, year_sample, args.target, model_name, f"test_{year}")
    summary = pd.DataFrame.from_records(records)

    test_predictions = samples[-1].loc[
        :, ["date", "ticker", args.target, "prediction", "model", "scope"]
    ]
    importance = pd.DataFrame(
        {
            "factor": FACTOR_COLUMNS,
            "gain_importance": final_model.booster_.feature_importance(importance_type="gain"),
            "split_importance": final_model.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("gain_importance", ascending=False)
    importance["gain_fraction"] = importance["gain_importance"] / importance["gain_importance"].sum()

    for path in [args.predictions_output, args.summary_output, args.importance_output]:
        path.parent.mkdir(parents=True, exist_ok=True)
    test_predictions.to_csv(args.predictions_output, index=False, compression="infer")
    summary.to_csv(args.summary_output, index=False)
    importance.to_csv(args.importance_output, index=False)

    print("\nDaily rank IC by sample:")
    print(
        summary.loc[:, ["model", "scope", "observations", "mean_ic", "ic_t_stat", "positive_rate"]]
        .to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print("\nFeature importance by gain:")
    print(
        importance.loc[:, ["factor", "gain_fraction"]]
        .head(12)
        .to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print(f"\nSaved predictions to {args.predictions_output}")
    print(f"Saved IC summary to {args.summary_output}")
    print(f"Saved feature importance to {args.importance_output}")


if __name__ == "__main__":
    main()
