from __future__ import annotations

import argparse
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mlp_ic import (
    SnapshotMLP,
    calculate_daily_ic,
    predict,
    prepare_dataset,
    set_seed,
    summarize_ic,
    tensors,
)
from qar.factors import FACTOR_COLUMNS


TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class Strategy:
    name: str
    window_days: int | None
    half_life_days: int | None = None


STRATEGIES = [
    Strategy("rolling_1y", TRADING_DAYS_PER_YEAR),
    Strategy("rolling_2y", 2 * TRADING_DAYS_PER_YEAR),
    Strategy("rolling_3y", 3 * TRADING_DAYS_PER_YEAR),
    Strategy("expanding", None),
    Strategy("expanding_weighted_2y", None, 2 * TRADING_DAYS_PER_YEAR),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare rolling, expanding, and recency-weighted MLPs with Ridge."
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/model_dataset.csv"))
    parser.add_argument("--targets", type=Path, default=Path("data/targets.csv"))
    parser.add_argument("--target", default="forward_return_20d")
    parser.add_argument("--first-test-date", default="2024-01-31")
    parser.add_argument("--purge-days", type=int, default=20)
    parser.add_argument("--validation-days", type=int, default=126)
    parser.add_argument("--validation-purge-days", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ridge-alpha", type=float, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("reports/rolling_20d_predictions.csv"),
    )
    parser.add_argument(
        "--summary-output", type=Path, default=Path("reports/rolling_20d_ic_summary.csv")
    )
    parser.add_argument(
        "--folds-output", type=Path, default=Path("reports/rolling_20d_folds.csv")
    )
    return parser.parse_args()


def build_fold(
    dataset: pd.DataFrame,
    first_test_date: pd.Timestamp,
    test_year: int,
    strategy: Strategy,
    purge_days: int,
    validation_days: int,
    validation_purge_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    year_start = max(pd.Timestamp(f"{test_year}-01-01"), first_test_date)
    year_end = pd.Timestamp(f"{test_year}-12-31")
    test = dataset.loc[dataset["date"].between(year_start, year_end)].copy()
    if test.empty:
        raise ValueError(f"No test observations for {test_year}.")

    first_date = test["date"].min()
    prior_dates = pd.Index(dataset.loc[dataset["date"].lt(first_date), "date"].unique()).sort_values()
    eligible_dates = prior_dates[:-purge_days] if purge_days else prior_dates
    if strategy.window_days is not None:
        eligible_dates = eligible_dates[-strategy.window_days :]
    if len(eligible_dates) <= validation_days + validation_purge_days:
        raise ValueError(f"Not enough dates for {strategy.name} in test year {test_year}.")

    validation_dates = eligible_dates[-validation_days:]
    pre_validation_dates = eligible_dates[:-validation_days]
    fit_dates = (
        pre_validation_dates[:-validation_purge_days]
        if validation_purge_days
        else pre_validation_dates
    )
    fit = dataset.loc[dataset["date"].isin(fit_dates)].copy()
    validation = dataset.loc[dataset["date"].isin(validation_dates)].copy()
    full_train = dataset.loc[dataset["date"].isin(eligible_dates)].copy()
    return fit, validation, full_train, test


def recency_weights(frame: pd.DataFrame, half_life_days: int | None) -> np.ndarray:
    if half_life_days is None:
        return np.ones(len(frame), dtype=np.float32)
    ordered_dates = pd.Index(frame["date"].drop_duplicates().sort_values())
    ages = pd.Series(np.arange(len(ordered_dates) - 1, -1, -1), index=ordered_dates)
    weights = np.power(0.5, frame["date"].map(ages).to_numpy() / half_life_days)
    return (weights / weights.mean()).astype(np.float32)


def make_weighted_loader(
    frame: pd.DataFrame,
    weights: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    features, targets = tensors(frame)
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    return DataLoader(
        TensorDataset(features, targets, weight_tensor),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=pin_memory,
    )


def validation_loss(model: nn.Module, frame: pd.DataFrame, device: torch.device, batch_size: int) -> float:
    features, targets = tensors(frame)
    loader = DataLoader(TensorDataset(features, targets), batch_size=batch_size * 2, shuffle=False)
    loss_function = nn.HuberLoss(delta=1.0, reduction="sum")
    total_loss = 0.0
    rows = 0
    model.eval()
    with torch.no_grad():
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device, non_blocking=True)
            batch_targets = batch_targets.to(device, non_blocking=True)
            total_loss += loss_function(model(batch_features), batch_targets).item()
            rows += len(batch_features)
    return total_loss / rows


def select_epoch(
    fit: pd.DataFrame,
    validation: pd.DataFrame,
    weights: np.ndarray,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[SnapshotMLP, int, float]:
    set_seed(args.seed)
    model = SnapshotMLP(len(FACTOR_COLUMNS)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.HuberLoss(delta=1.0, reduction="none")
    loader = make_weighted_loader(
        fit, weights, args.batch_size, True, args.seed, device.type == "cuda"
    )
    best_epoch = 0
    best_validation_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for features, targets, batch_weights in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_weights = batch_weights.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            row_losses = loss_function(model(features), targets)
            loss = (row_losses * batch_weights).sum() / batch_weights.sum()
            loss.backward()
            optimizer.step()

        current_loss = validation_loss(model, validation, device, args.batch_size)
        if current_loss < best_validation_loss - 1e-6:
            best_validation_loss = current_loss
            best_epoch = epoch
            best_state = deepcopy(
                {name: value.detach().cpu() for name, value in model.state_dict().items()}
            )
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break
    if best_epoch == 0 or best_state is None:
        raise RuntimeError("Epoch selection failed.")
    model.load_state_dict(best_state)
    return model, best_epoch, best_validation_loss


def fit_mlp(
    frame: pd.DataFrame,
    weights: np.ndarray,
    epochs: int,
    device: torch.device,
    args: argparse.Namespace,
) -> SnapshotMLP:
    set_seed(args.seed)
    model = SnapshotMLP(len(FACTOR_COLUMNS)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.HuberLoss(delta=1.0, reduction="none")
    loader = make_weighted_loader(
        frame, weights, args.batch_size, True, args.seed, device.type == "cuda"
    )
    for _ in range(epochs):
        model.train()
        for features, targets, batch_weights in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_weights = batch_weights.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            row_losses = loss_function(model(features), targets)
            loss = (row_losses * batch_weights).sum() / batch_weights.sum()
            loss.backward()
            optimizer.step()
    return model


def score_predictions(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    target: str,
    model_name: str,
    strategy_name: str,
    test_year: int,
) -> pd.DataFrame:
    scored = frame.loc[:, ["date", "ticker", target]].copy()
    scored["prediction"] = predictions
    scored["model"] = model_name
    scored["strategy"] = strategy_name
    scored["test_year"] = test_year
    return scored


def model_ic(model: nn.Module, frame: pd.DataFrame, device: torch.device, args: argparse.Namespace) -> float:
    scored = score_predictions(
        frame,
        predict(model, frame, device, args.batch_size),
        args.target,
        "mlp",
        "diagnostic",
        int(frame["date"].max().year),
    )
    return calculate_daily_ic(scored, "prediction", args.target)["ic"].mean()


def array_ic(frame: pd.DataFrame, predictions: np.ndarray, target: str) -> float:
    scored = frame.loc[:, ["date", "ticker", target]].copy()
    scored["prediction"] = predictions
    return calculate_daily_ic(scored, "prediction", target)["ic"].mean()


def summarize_predictions(predictions: pd.DataFrame, target: str) -> pd.DataFrame:
    records = []
    for (model_name, strategy_name), values in predictions.groupby(["model", "strategy"], sort=True):
        daily_ic = calculate_daily_ic(values, "prediction", target)
        record = summarize_ic(daily_ic, model_name, "all_test")
        record["strategy"] = strategy_name
        records.append(record)
        for year, year_values in values.groupby("test_year", sort=True):
            year_ic = calculate_daily_ic(year_values, "prediction", target)
            record = summarize_ic(year_ic, model_name, str(year))
            record["strategy"] = strategy_name
            records.append(record)
    return pd.DataFrame.from_records(records)


def main() -> None:
    args = parse_args()
    first_test_date = pd.Timestamp(args.first_test_date)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    dataset = prepare_dataset(args.dataset, args.targets, args.target)
    test_years = sorted(
        year for year in dataset.loc[dataset["date"].ge(first_test_date), "date"].dt.year.unique()
    )
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Test years: {test_years}")

    prediction_frames = []
    fold_records = []
    for strategy in STRATEGIES:
        for test_year in test_years:
            fit, validation, full_train, test = build_fold(
                dataset,
                first_test_date,
                test_year,
                strategy,
                args.purge_days,
                args.validation_days,
                args.validation_purge_days,
            )
            fit_weights = recency_weights(fit, strategy.half_life_days)
            selection_model, best_epoch, best_validation_loss = select_epoch(
                fit, validation, fit_weights, device, args
            )
            selection_train_ic = model_ic(selection_model, fit, device, args)
            selection_validation_ic = model_ic(selection_model, validation, device, args)
            full_weights = recency_weights(full_train, strategy.half_life_days)
            mlp = fit_mlp(full_train, full_weights, best_epoch, device, args)
            mlp_train_ic = model_ic(mlp, full_train, device, args)
            mlp_predictions = predict(mlp, test, device, args.batch_size)
            mlp_test_ic = array_ic(test, mlp_predictions, args.target)
            prediction_frames.append(
                score_predictions(test, mlp_predictions, args.target, "mlp", strategy.name, test_year)
            )

            ridge_alpha = args.ridge_alpha * len(full_train) / 64_320
            ridge = Ridge(alpha=ridge_alpha)
            ridge.fit(
                full_train[FACTOR_COLUMNS],
                full_train["target_zscore"],
                sample_weight=full_weights,
            )
            ridge_train_predictions = ridge.predict(full_train[FACTOR_COLUMNS])
            ridge_test_predictions = ridge.predict(test[FACTOR_COLUMNS])
            prediction_frames.append(
                score_predictions(
                    test,
                    ridge_test_predictions,
                    args.target,
                    "ridge",
                    strategy.name,
                    test_year,
                )
            )
            fold_records.append(
                {
                    "strategy": strategy.name,
                    "test_year": test_year,
                    "train_start": full_train["date"].min(),
                    "train_end": full_train["date"].max(),
                    "train_dates": full_train["date"].nunique(),
                    "train_rows": len(full_train),
                    "validation_start": validation["date"].min(),
                    "validation_end": validation["date"].max(),
                    "selected_epoch": best_epoch,
                    "validation_loss": best_validation_loss,
                    "selection_train_ic": selection_train_ic,
                    "selection_validation_ic": selection_validation_ic,
                    "mlp_final_train_ic": mlp_train_ic,
                    "mlp_test_ic": mlp_test_ic,
                    "ridge_alpha": ridge_alpha,
                    "ridge_train_ic": array_ic(
                        full_train, ridge_train_predictions, args.target
                    ),
                    "ridge_test_ic": array_ic(test, ridge_test_predictions, args.target),
                    "test_start": test["date"].min(),
                    "test_end": test["date"].max(),
                }
            )
            print(
                f"{strategy.name:22s} {test_year}: train {full_train['date'].min().date()} "
                f"to {full_train['date'].max().date()}, epoch {best_epoch}"
            )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    folds = pd.DataFrame.from_records(fold_records)
    summary = summarize_predictions(predictions, args.target)
    for output_path in [args.predictions_output, args.summary_output, args.folds_output]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.predictions_output, index=False)
    summary.to_csv(args.summary_output, index=False)
    folds.to_csv(args.folds_output, index=False)

    overall = summary.loc[summary["scope"].eq("all_test")].sort_values(
        ["model", "mean_ic"], ascending=[True, False]
    )
    print("\nAggregate walk-forward IC:")
    print(
        overall.loc[
            :, ["model", "strategy", "observations", "mean_ic", "ic_t_stat", "positive_rate"]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print(f"\nSaved predictions to {args.predictions_output}")
    print(f"Saved IC summary to {args.summary_output}")
    print(f"Saved folds to {args.folds_output}")


if __name__ == "__main__":
    main()
