from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from ic_robustness import robust_summary
from mlp_ic import calculate_daily_ic, prepare_dataset, split_dataset
from qar.factors import FACTOR_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test Ridge-LightGBM blends and LightGBM learning Ridge residuals."
    )
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/sp500_current/model_dataset_20d.csv.gz")
    )
    parser.add_argument("--targets", type=Path, default=Path("data/sp500_current/targets.csv.gz"))
    parser.add_argument("--target", default="forward_return_20d")
    parser.add_argument("--test-start", default="2024-01-31")
    parser.add_argument("--purge-days", type=int, default=20)
    parser.add_argument("--validation-days", type=int, default=252)
    parser.add_argument("--validation-purge-days", type=int, default=20)
    parser.add_argument("--trees", type=int, default=2_000)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--ridge-alpha", type=float, default=16_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("reports/sp500_current_ridge_lightgbm_blend_predictions.csv.gz"),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("reports/sp500_current_ridge_lightgbm_blend_summary.csv"),
    )
    parser.add_argument(
        "--grid-output",
        type=Path,
        default=Path("reports/sp500_current_ridge_lightgbm_validation_grid.csv"),
    )
    parser.add_argument(
        "--correlation-output",
        type=Path,
        default=Path("reports/sp500_current_model_prediction_correlations.csv"),
    )
    parser.add_argument(
        "--importance-output",
        type=Path,
        default=Path("reports/sp500_current_residual_lightgbm_importance.csv"),
    )
    return parser.parse_args()


def lightgbm_parameters(args: argparse.Namespace, trees: int) -> dict[str, object]:
    return {
        "objective": "regression_l2",
        "n_estimators": trees,
        "learning_rate": args.learning_rate,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 500,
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


def fit_with_early_stopping(
    fit: pd.DataFrame,
    fit_target: np.ndarray | pd.Series,
    validation: pd.DataFrame,
    validation_target: np.ndarray | pd.Series,
    args: argparse.Namespace,
    label: str,
) -> tuple[lgb.LGBMRegressor, int]:
    print(f"Training {label} selection model...", flush=True)
    model = lgb.LGBMRegressor(**lightgbm_parameters(args, args.trees))
    model.fit(
        fit[FACTOR_COLUMNS],
        fit_target,
        eval_set=[(validation[FACTOR_COLUMNS], validation_target)],
        eval_metric="l2",
        callbacks=[
            lgb.early_stopping(args.early_stopping_rounds, verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )
    best_iteration = model.best_iteration_ or args.trees
    print(f"Selected {best_iteration} trees for {label}")
    return model, best_iteration


def fit_final_lightgbm(
    frame: pd.DataFrame,
    target: np.ndarray | pd.Series,
    trees: int,
    args: argparse.Namespace,
) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**lightgbm_parameters(args, trees))
    model.fit(frame[FACTOR_COLUMNS], target)
    return model


def prediction_frame(frame: pd.DataFrame, target: str, **predictions: np.ndarray) -> pd.DataFrame:
    output = frame.loc[:, ["date", "ticker", target]].copy()
    for name, values in predictions.items():
        output[name] = values
    return output


def cross_sectional_zscore(frame: pd.DataFrame, column: str) -> pd.Series:
    grouped = frame.groupby("date", sort=False)[column]
    means = grouped.transform("mean")
    standard_deviations = grouped.transform(lambda values: values.std(ddof=0))
    return (frame[column] - means) / standard_deviations.mask(standard_deviations.eq(0))


def mean_ic(frame: pd.DataFrame, prediction_column: str, target: str) -> float:
    return calculate_daily_ic(frame, prediction_column, target)["ic"].mean()


def choose_blends(validation: pd.DataFrame, target: str) -> tuple[float, float, pd.DataFrame]:
    validation = validation.copy()
    validation["ridge_zscore"] = cross_sectional_zscore(validation, "ridge")
    validation["raw_lightgbm_zscore"] = cross_sectional_zscore(validation, "raw_lightgbm")
    records = []

    for lightgbm_weight in np.linspace(-1, 1, 41):
        validation["candidate"] = (
            (1 - lightgbm_weight) * validation["ridge_zscore"]
            + lightgbm_weight * validation["raw_lightgbm_zscore"]
        )
        records.append(
            {
                "method": "ridge_raw_lightgbm_blend",
                "parameter": lightgbm_weight,
                "validation_ic": mean_ic(validation, "candidate", target),
            }
        )

    for residual_multiplier in np.linspace(-2, 2, 41):
        validation["candidate"] = (
            validation["ridge"] + residual_multiplier * validation["residual_lightgbm"]
        )
        records.append(
            {
                "method": "ridge_plus_residual_lightgbm",
                "parameter": residual_multiplier,
                "validation_ic": mean_ic(validation, "candidate", target),
            }
        )

    grid = pd.DataFrame.from_records(records)
    grid["absolute_parameter"] = grid["parameter"].abs()
    raw_grid = grid.loc[grid["method"].eq("ridge_raw_lightgbm_blend")]
    residual_grid = grid.loc[grid["method"].eq("ridge_plus_residual_lightgbm")]
    raw_weight = float(
        raw_grid.sort_values(
            ["validation_ic", "absolute_parameter"], ascending=[False, True]
        ).iloc[0]["parameter"]
    )
    residual_multiplier = float(
        residual_grid.sort_values(
            ["validation_ic", "absolute_parameter"], ascending=[False, True]
        ).iloc[0]["parameter"]
    )
    return raw_weight, residual_multiplier, grid


def add_selected_predictions(
    frame: pd.DataFrame,
    raw_lightgbm_weight: float,
    residual_multiplier: float,
) -> pd.DataFrame:
    frame = frame.copy()
    frame["ridge_zscore"] = cross_sectional_zscore(frame, "ridge")
    frame["raw_lightgbm_zscore"] = cross_sectional_zscore(frame, "raw_lightgbm")
    frame["ridge_raw_lightgbm_blend"] = (
        (1 - raw_lightgbm_weight) * frame["ridge_zscore"]
        + raw_lightgbm_weight * frame["raw_lightgbm_zscore"]
    )
    frame["ridge_plus_residual_lightgbm"] = (
        frame["ridge"] + residual_multiplier * frame["residual_lightgbm"]
    )
    return frame


def prediction_correlations(
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    columns = ["ridge", "raw_lightgbm", "residual_lightgbm"]
    records = []
    for sample_name, frame in [("validation", validation), ("test", test)]:
        for left, right in combinations(columns, 2):
            daily_correlations = []
            for _, date_values in frame.groupby("date", sort=True):
                daily_correlations.append(date_values[left].corr(date_values[right], method="spearman"))
            values = pd.Series(daily_correlations).dropna()
            records.append(
                {
                    "sample": sample_name,
                    "left_model": left,
                    "right_model": right,
                    "observations": len(values),
                    "mean_daily_spearman": values.mean(),
                    "median_daily_spearman": values.median(),
                }
            )
    return pd.DataFrame.from_records(records)


def robust_test_summary(
    test: pd.DataFrame,
    target: str,
    bootstrap_samples: int,
    seed: int,
) -> pd.DataFrame:
    prediction_columns = [
        "ridge",
        "raw_lightgbm",
        "residual_lightgbm",
        "ridge_raw_lightgbm_blend",
        "ridge_plus_residual_lightgbm",
    ]
    records = []
    for column in prediction_columns:
        daily_ic = calculate_daily_ic(test, column, target)
        records.append(
            robust_summary(
                daily_ic,
                model_name=column,
                hac_lags=20,
                block_length=20,
                bootstrap_samples=bootstrap_samples,
                seed=seed,
            )
        )
    return pd.DataFrame.from_records(records)


def main() -> None:
    args = parse_args()
    dataset = prepare_dataset(args.dataset, args.targets, args.target)
    fit, validation, full_train, test = split_dataset(
        dataset,
        test_start=pd.Timestamp(args.test_start),
        test_end=None,
        purge_days=args.purge_days,
        validation_days=args.validation_days,
        validation_purge_days=args.validation_purge_days,
    )
    selection_ridge_alpha = args.ridge_alpha * len(fit) / len(full_train)
    selection_ridge = Ridge(alpha=selection_ridge_alpha)
    selection_ridge.fit(fit[FACTOR_COLUMNS], fit["target_zscore"])
    fit_ridge_predictions = selection_ridge.predict(fit[FACTOR_COLUMNS])
    validation_ridge_predictions = selection_ridge.predict(validation[FACTOR_COLUMNS])

    raw_selection_model, raw_trees = fit_with_early_stopping(
        fit, fit["target_zscore"], validation, validation["target_zscore"], args, "raw LightGBM"
    )
    fit_residual_target = fit["target_zscore"].to_numpy() - fit_ridge_predictions
    validation_residual_target = (
        validation["target_zscore"].to_numpy() - validation_ridge_predictions
    )
    residual_selection_model, residual_trees = fit_with_early_stopping(
        fit,
        fit_residual_target,
        validation,
        validation_residual_target,
        args,
        "residual LightGBM",
    )

    validation_predictions = prediction_frame(
        validation,
        args.target,
        ridge=validation_ridge_predictions,
        raw_lightgbm=raw_selection_model.predict(
            validation[FACTOR_COLUMNS], num_iteration=raw_trees
        ),
        residual_lightgbm=residual_selection_model.predict(
            validation[FACTOR_COLUMNS], num_iteration=residual_trees
        ),
    )
    raw_weight, residual_multiplier, grid = choose_blends(validation_predictions, args.target)
    validation_predictions = add_selected_predictions(
        validation_predictions, raw_weight, residual_multiplier
    )
    print(f"Validation-selected raw LightGBM blend weight: {raw_weight:.2f}")
    print(f"Validation-selected residual multiplier: {residual_multiplier:.2f}")

    final_ridge = Ridge(alpha=args.ridge_alpha)
    final_ridge.fit(full_train[FACTOR_COLUMNS], full_train["target_zscore"])
    full_ridge_predictions = final_ridge.predict(full_train[FACTOR_COLUMNS])
    test_ridge_predictions = final_ridge.predict(test[FACTOR_COLUMNS])
    raw_final_model = fit_final_lightgbm(
        full_train, full_train["target_zscore"], raw_trees, args
    )
    full_residual_target = full_train["target_zscore"].to_numpy() - full_ridge_predictions
    residual_final_model = fit_final_lightgbm(
        full_train, full_residual_target, residual_trees, args
    )
    test_predictions = prediction_frame(
        test,
        args.target,
        ridge=test_ridge_predictions,
        raw_lightgbm=raw_final_model.predict(test[FACTOR_COLUMNS]),
        residual_lightgbm=residual_final_model.predict(test[FACTOR_COLUMNS]),
    )
    test_predictions = add_selected_predictions(
        test_predictions, raw_weight, residual_multiplier
    )

    correlations = prediction_correlations(validation_predictions, test_predictions)
    summary = robust_test_summary(
        test_predictions, args.target, args.bootstrap_samples, args.seed
    )
    summary["raw_lightgbm_weight"] = raw_weight
    summary["residual_multiplier"] = residual_multiplier
    summary["raw_lightgbm_trees"] = raw_trees
    summary["residual_lightgbm_trees"] = residual_trees
    residual_importance = pd.DataFrame(
        {
            "factor": FACTOR_COLUMNS,
            "gain_importance": residual_final_model.booster_.feature_importance(
                importance_type="gain"
            ),
        }
    ).sort_values("gain_importance", ascending=False)
    residual_importance["gain_fraction"] = (
        residual_importance["gain_importance"] / residual_importance["gain_importance"].sum()
    )

    for path in [
        args.predictions_output,
        args.summary_output,
        args.grid_output,
        args.correlation_output,
        args.importance_output,
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
    test_predictions.to_csv(args.predictions_output, index=False, compression="infer")
    summary.to_csv(args.summary_output, index=False)
    grid.to_csv(args.grid_output, index=False)
    correlations.to_csv(args.correlation_output, index=False)
    residual_importance.to_csv(args.importance_output, index=False)

    print("\nAutocorrelation-robust test IC:")
    print(
        summary.loc[
            :,
            [
                "model",
                "mean_ic",
                "effective_observations_20_lags",
                "naive_t_stat",
                "newey_west_t_stat",
                "bootstrap_ci_2_5",
                "bootstrap_ci_97_5",
            ],
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print("\nDaily prediction correlations:")
    print(correlations.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved summary to {args.summary_output}")
    print(f"Saved validation grid to {args.grid_output}")
    print(f"Saved correlations to {args.correlation_output}")


if __name__ == "__main__":
    main()
