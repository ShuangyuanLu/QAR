from __future__ import annotations

import argparse
import math
import random
import re
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from qar.factors import FACTOR_COLUMNS


class SnapshotMLP(nn.Module):
    """Small MLP that maps one date's factor snapshot to one return forecast."""

    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(16, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a leakage-safe snapshot MLP and measure out-of-sample daily rank IC."
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/model_dataset.csv"))
    parser.add_argument(
        "--targets",
        type=Path,
        default=Path("data/targets.csv"),
        help="Target file used when --target is not already present in --dataset.",
    )
    parser.add_argument("--target", default="forward_return_5d")
    parser.add_argument("--test-start", default="2024-01-31")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--purge-days", type=int, default=20)
    parser.add_argument("--validation-days", type=int, default=252)
    parser.add_argument(
        "--validation-purge-days",
        type=int,
        default=None,
        help="Defaults to the horizon inferred from --target.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--fixed-epochs",
        type=int,
        default=None,
        help="Skip epoch selection and refit for this many epochs (useful for controlled comparisons).",
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--early-stopping-metric",
        choices=["loss", "ic"],
        default="loss",
        help="Select the best epoch using validation Huber loss or mean daily rank IC.",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--predictions-output", type=Path, default=Path("reports/mlp_oos_predictions.csv")
    )
    parser.add_argument("--summary-output", type=Path, default=Path("reports/mlp_ic_summary.csv"))
    parser.add_argument(
        "--history-output", type=Path, default=Path("reports/mlp_training_history.csv")
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=1_000_000,
        help="Ridge alpha for a freshly fitted, same-sample notebook baseline.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cross_sectional_zscore(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    grouped = frame.groupby("date", sort=False)[columns]
    means = grouped.transform("mean")
    standard_deviations = grouped.transform(lambda values: values.std(ddof=0))
    return (frame[columns] - means) / standard_deviations.mask(standard_deviations.eq(0))


def infer_target_horizon(target: str) -> int:
    match = re.search(r"_(\d+)d$", target)
    if not match:
        raise ValueError(f"Could not infer a horizon from target column {target!r}.")
    return int(match.group(1))


def prepare_dataset(input_path: Path, targets_path: Path, target: str) -> pd.DataFrame:
    dataset = pd.read_csv(input_path, parse_dates=["date"])
    if target not in dataset.columns:
        targets = pd.read_csv(targets_path, parse_dates=["date"], usecols=["date", "ticker", target])
        targets["ticker"] = targets["ticker"].astype(str).str.upper()
        dataset["ticker"] = dataset["ticker"].astype(str).str.upper()
        dataset = dataset.merge(targets, on=["date", "ticker"], how="left", validate="one_to_one")
    required = ["date", "ticker", *FACTOR_COLUMNS, target]
    missing = [column for column in required if column not in dataset.columns]
    if missing:
        raise ValueError(f"{input_path} is missing columns: {', '.join(missing)}")

    dataset = dataset.loc[:, required].replace([np.inf, -np.inf], np.nan).dropna().copy()
    dataset = dataset.sort_values(["date", "ticker"]).reset_index(drop=True)
    dataset[FACTOR_COLUMNS] = cross_sectional_zscore(dataset, FACTOR_COLUMNS)
    dataset["target_zscore"] = cross_sectional_zscore(dataset, [target])[target]
    dataset = dataset.dropna(subset=[*FACTOR_COLUMNS, "target_zscore"])
    return dataset.reset_index(drop=True)


def split_dataset(
    dataset: pd.DataFrame,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp | None,
    purge_days: int,
    validation_days: int,
    validation_purge_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates_before_test = pd.Index(dataset.loc[dataset["date"].lt(test_start), "date"].unique()).sort_values()
    if len(dates_before_test) <= purge_days:
        raise ValueError("Not enough dates before the test period for the requested purge.")
    eligible_train_dates = dates_before_test[:-purge_days] if purge_days else dates_before_test

    if len(eligible_train_dates) <= validation_days + validation_purge_days:
        raise ValueError("Not enough training dates for the requested validation period and purge.")
    validation_dates = eligible_train_dates[-validation_days:]
    pre_validation_dates = eligible_train_dates[:-validation_days]
    fit_dates = (
        pre_validation_dates[:-validation_purge_days]
        if validation_purge_days
        else pre_validation_dates
    )

    fit = dataset.loc[dataset["date"].isin(fit_dates)].copy()
    validation = dataset.loc[dataset["date"].isin(validation_dates)].copy()
    full_train = dataset.loc[dataset["date"].isin(eligible_train_dates)].copy()
    test_mask = dataset["date"].ge(test_start)
    if test_end is not None:
        test_mask &= dataset["date"].le(test_end)
    test = dataset.loc[test_mask].copy()
    if test.empty:
        raise ValueError("The requested test period contains no observations.")
    return fit, validation, full_train, test


def tensors(frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.tensor(frame[FACTOR_COLUMNS].to_numpy(dtype=np.float32), dtype=torch.float32)
    targets = torch.tensor(frame["target_zscore"].to_numpy(dtype=np.float32), dtype=torch.float32)
    return features, targets


def make_loader(
    frame: pd.DataFrame,
    batch_size: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    features, targets = tensors(frame)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(features, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        pin_memory=pin_memory,
    )


def mean_loss(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_rows = 0
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            loss = loss_function(model(features), targets)
            total_loss += loss.item() * len(features)
            total_rows += len(features)
    return total_loss / total_rows


def train_with_early_stopping(
    fit: pd.DataFrame,
    validation: pd.DataFrame,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[SnapshotMLP, int, pd.DataFrame]:
    set_seed(args.seed)
    model = SnapshotMLP(len(FACTOR_COLUMNS)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.HuberLoss(delta=1.0)
    fit_loader = make_loader(fit, args.batch_size, True, args.seed, device.type == "cuda")
    validation_loader = make_loader(
        validation, args.batch_size * 2, False, args.seed, device.type == "cuda"
    )

    best_epoch = 0
    best_score = math.inf if args.early_stopping_metric == "loss" else -math.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    records: list[dict[str, float | int | str]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        rows = 0
        for features, targets in fit_loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features), targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(features)
            rows += len(features)

        train_loss = running_loss / rows
        validation_loss = mean_loss(model, validation_loader, loss_function, device)
        validation_predictions = predict(model, validation, device, args.batch_size)
        validation_scored = validation.loc[:, ["date", "ticker", args.target]].copy()
        validation_scored["prediction"] = validation_predictions
        validation_ic = calculate_daily_ic(
            validation_scored, "prediction", args.target
        )["ic"].mean()
        records.append(
            {
                "stage": "early_stopping",
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_ic": validation_ic,
                "selection_metric": args.early_stopping_metric,
            }
        )
        if args.early_stopping_metric == "ic":
            print(
                f"Epoch {epoch:3d}: validation IC {validation_ic:+.6f}, "
                f"validation loss {validation_loss:.6f}",
                flush=True,
            )

        improved = (
            validation_loss < best_score - 1e-6
            if args.early_stopping_metric == "loss"
            else validation_ic > best_score + 1e-6
        )
        if improved:
            best_epoch = epoch
            best_score = validation_loss if args.early_stopping_metric == "loss" else validation_ic
            best_state = deepcopy({name: value.detach().cpu() for name, value in model.state_dict().items()})
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state.")
    model.load_state_dict(best_state)
    return model, best_epoch, pd.DataFrame.from_records(records)


def refit_model(
    full_train: pd.DataFrame,
    epochs: int,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[SnapshotMLP, pd.DataFrame]:
    set_seed(args.seed)
    model = SnapshotMLP(len(FACTOR_COLUMNS)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.HuberLoss(delta=1.0)
    loader = make_loader(full_train, args.batch_size, True, args.seed, device.type == "cuda")
    records = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        rows = 0
        for features, targets in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features), targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(features)
            rows += len(features)
        records.append(
            {
                "stage": "full_refit",
                "epoch": epoch,
                "train_loss": running_loss / rows,
                "validation_loss": np.nan,
                "validation_ic": np.nan,
                "selection_metric": args.early_stopping_metric,
            }
        )
    return model, pd.DataFrame.from_records(records)


def predict(model: nn.Module, frame: pd.DataFrame, device: torch.device, batch_size: int) -> np.ndarray:
    features, _ = tensors(frame)
    loader = DataLoader(features, batch_size=batch_size * 2, shuffle=False, pin_memory=device.type == "cuda")
    predictions = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            predictions.append(model(batch.to(device, non_blocking=True)).cpu().numpy())
    return np.concatenate(predictions)


def calculate_daily_ic(frame: pd.DataFrame, prediction_column: str, target: str) -> pd.DataFrame:
    records = []
    for date, values in frame.groupby("date", sort=True):
        valid = values[[prediction_column, target]].dropna()
        if len(valid) < 5:
            continue
        ic = valid[prediction_column].corr(valid[target], method="spearman")
        records.append({"date": date, "ic": ic, "assets": len(valid)})
    return pd.DataFrame.from_records(records).dropna(subset=["ic"])


def summarize_ic(daily_ic: pd.DataFrame, model: str, scope: str) -> dict[str, float | int | str]:
    values = daily_ic["ic"]
    standard_deviation = values.std(ddof=1)
    t_stat = values.mean() / (standard_deviation / math.sqrt(len(values))) if standard_deviation > 0 else np.nan
    return {
        "model": model,
        "scope": scope,
        "start": daily_ic["date"].min(),
        "end": daily_ic["date"].max(),
        "observations": len(values),
        "mean_ic": values.mean(),
        "median_ic": values.median(),
        "ic_std": standard_deviation,
        "ic_t_stat": t_stat,
        "positive_rate": values.gt(0).mean(),
        "average_assets": daily_ic["assets"].mean(),
    }


def scored_frame(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    target: str,
    prediction_column: str,
) -> pd.DataFrame:
    scored = frame.loc[:, ["date", "ticker", target]].copy()
    scored[prediction_column] = predictions
    return scored


def build_summaries(
    target: str,
    scored_samples: list[tuple[str, str, pd.DataFrame, str]],
) -> pd.DataFrame:
    records = []
    for model_name, scope, frame, prediction_column in scored_samples:
        daily_ic = calculate_daily_ic(frame, prediction_column, target)
        records.append(summarize_ic(daily_ic, model_name, scope))
        if model_name == "mlp" and scope == "test":
            for year, year_ic in daily_ic.groupby(daily_ic["date"].dt.year, sort=True):
                records.append(summarize_ic(year_ic, model_name, f"test_{year}"))
    return pd.DataFrame.from_records(records)


def main() -> None:
    args = parse_args()
    if args.validation_purge_days is None:
        args.validation_purge_days = infer_target_horizon(args.target)
    if args.purge_days < 0 or args.validation_purge_days < 0:
        raise ValueError("Purge lengths cannot be negative.")
    test_start = pd.Timestamp(args.test_start)
    test_end = pd.Timestamp(args.test_end) if args.test_end else None
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    dataset = prepare_dataset(args.dataset, args.targets, args.target)
    fit, validation, full_train, test = split_dataset(
        dataset,
        test_start=test_start,
        test_end=test_end,
        purge_days=args.purge_days,
        validation_days=args.validation_days,
        validation_purge_days=args.validation_purge_days,
    )
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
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

    if args.fixed_epochs is None:
        selection_model, best_epoch, early_history = train_with_early_stopping(
            fit, validation, device, args
        )
        selected_row = early_history.loc[early_history["epoch"].eq(best_epoch)].iloc[0]
        selected_value = selected_row[
            "validation_ic" if args.early_stopping_metric == "ic" else "validation_loss"
        ]
        print(
            f"Selected epoch: {best_epoch} by validation {args.early_stopping_metric} "
            f"({selected_value:.6f})"
        )
        selection_train_scored = scored_frame(
            fit, predict(selection_model, fit, device, args.batch_size), args.target, "prediction"
        )
        validation_scored = scored_frame(
            validation,
            predict(selection_model, validation, device, args.batch_size),
            args.target,
            "prediction",
        )
    else:
        if args.fixed_epochs <= 0:
            raise ValueError("fixed-epochs must be positive.")
        best_epoch = args.fixed_epochs
        early_history = pd.DataFrame()
        selection_train_scored = None
        validation_scored = None
        print(f"Using fixed epoch count: {best_epoch}")
    model, refit_history = refit_model(full_train, best_epoch, device, args)

    final_train_scored = scored_frame(
        full_train, predict(model, full_train, device, args.batch_size), args.target, "prediction"
    )
    output = test.loc[:, ["date", "ticker", args.target, "target_zscore"]].rename(
        columns={args.target: "actual_return", "target_zscore": "actual_target_zscore"}
    )
    output["prediction"] = predict(model, test, device, args.batch_size)
    output[args.target] = output["actual_return"]

    ridge_model = Ridge(alpha=args.ridge_alpha)
    ridge_model.fit(full_train[FACTOR_COLUMNS], full_train["target_zscore"])
    ridge_train_scored = scored_frame(
        full_train,
        ridge_model.predict(full_train[FACTOR_COLUMNS]),
        args.target,
        "ridge_prediction",
    )
    ridge_test_scored = scored_frame(
        test, ridge_model.predict(test[FACTOR_COLUMNS]), args.target, "ridge_prediction"
    )
    scored_samples = []
    if selection_train_scored is not None and validation_scored is not None:
        scored_samples.extend(
            [
                ("mlp", "selection_train", selection_train_scored, "prediction"),
                ("mlp", "validation", validation_scored, "prediction"),
            ]
        )
    scored_samples.extend(
        [
            ("mlp", "final_train", final_train_scored, "prediction"),
            ("mlp", "test", output, "prediction"),
            ("ridge", "final_train", ridge_train_scored, "ridge_prediction"),
            ("ridge", "test", ridge_test_scored, "ridge_prediction"),
        ]
    )
    summaries = build_summaries(args.target, scored_samples)

    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.history_output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.predictions_output, index=False)
    summaries.to_csv(args.summary_output, index=False)
    pd.concat([early_history, refit_history], ignore_index=True).to_csv(args.history_output, index=False)

    print("\nDaily rank IC by sample:")
    print(
        summaries.loc[:, ["model", "scope", "start", "end", "observations", "mean_ic", "ic_t_stat", "positive_rate"]]
        .to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print(f"\nSaved predictions to {args.predictions_output}")
    print(f"Saved IC summary to {args.summary_output}")
    print(f"Saved training history to {args.history_output}")


if __name__ == "__main__":
    main()
