from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from ic_robustness import robust_summary
from mlp_ic import SnapshotMLP, calculate_daily_ic, prepare_dataset
from qar.factors import FACTOR_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune MLP AdamW weight decay using pre-test walk-forward IC folds."
    )
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/sp500_current/model_dataset_20d.csv.gz")
    )
    parser.add_argument("--targets", type=Path, default=Path("data/sp500_current/targets.csv.gz"))
    parser.add_argument("--target", default="forward_return_20d")
    parser.add_argument("--validation-years", default="2021,2022,2023")
    parser.add_argument("--test-start", default="2024-01-31")
    parser.add_argument("--purge-days", type=int, default=20)
    parser.add_argument("--weight-decays", default="1e-4,1e-3,1e-2,3e-2")
    parser.add_argument("--baseline-weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--stability-penalty", type=float, default=0.5)
    parser.add_argument("--ridge-alpha", type=float, default=16_000_000)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--history-output",
        type=Path,
        default=Path("reports/sp500_current_mlp_weight_decay_folds.csv"),
    )
    parser.add_argument(
        "--selection-output",
        type=Path,
        default=Path("reports/sp500_current_mlp_weight_decay_selection.csv"),
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("reports/sp500_current_mlp_weight_decay_predictions.csv.gz"),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("reports/sp500_current_mlp_weight_decay_robust_summary.csv"),
    )
    return parser.parse_args()


def parse_values(raw: str, converter: type[int] | type[float]) -> list[int] | list[float]:
    values = [converter(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("At least one value is required.")
    return values


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_validation_fold(
    dataset: pd.DataFrame,
    validation_year: int,
    purge_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation = dataset.loc[dataset["date"].dt.year.eq(validation_year)].copy()
    if validation.empty:
        raise ValueError(f"No observations for validation year {validation_year}.")
    first_validation_date = validation["date"].min()
    prior_dates = pd.Index(
        dataset.loc[dataset["date"].lt(first_validation_date), "date"].unique()
    ).sort_values()
    train_dates = prior_dates[:-purge_days] if purge_days else prior_dates
    if train_dates.empty:
        raise ValueError(f"No training dates for validation year {validation_year}.")
    training = dataset.loc[dataset["date"].isin(train_dates)].copy()
    return training, validation


def frame_tensors(frame: pd.DataFrame, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.tensor(
        frame[FACTOR_COLUMNS].to_numpy(dtype=np.float32), dtype=torch.float32, device=device
    )
    targets = torch.tensor(
        frame["target_zscore"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device
    )
    return features, targets


def predict_tensor(model: nn.Module, features: torch.Tensor, batch_size: int) -> np.ndarray:
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size * 4):
            predictions.append(model(features[start : start + batch_size * 4]).cpu().numpy())
    return np.concatenate(predictions)


def validation_ic(
    validation: pd.DataFrame,
    predictions: np.ndarray,
    target: str,
) -> float:
    scored = validation.loc[:, ["date", "ticker", target]].copy()
    scored["prediction"] = predictions
    return calculate_daily_ic(scored, "prediction", target)["ic"].mean()


def train_fold(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    weight_decay: float,
    device: torch.device,
    args: argparse.Namespace,
    validation_year: int,
) -> list[dict[str, float | int]]:
    set_seed(args.seed)
    model = SnapshotMLP(len(FACTOR_COLUMNS)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=weight_decay
    )
    loss_function = nn.HuberLoss(delta=1.0)
    train_features, train_targets = frame_tensors(training, device)
    validation_features, _ = frame_tensors(validation, device)
    records = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        generator = torch.Generator(device=device).manual_seed(args.seed + epoch)
        permutation = torch.randperm(len(train_features), generator=generator, device=device)
        for start in range(0, len(train_features), args.batch_size):
            indices = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(train_features[indices]), train_targets[indices])
            loss.backward()
            optimizer.step()
        predictions = predict_tensor(model, validation_features, args.batch_size)
        ic = validation_ic(validation, predictions, args.target)
        records.append(
            {
                "weight_decay": weight_decay,
                "validation_year": validation_year,
                "epoch": epoch,
                "validation_ic": ic,
                "training_start": training["date"].min(),
                "training_end": training["date"].max(),
                "training_rows": len(training),
            }
        )
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"  wd={weight_decay:g}, year={validation_year}, epoch={epoch}: IC={ic:+.6f}",
                flush=True,
            )
    del train_features, train_targets, validation_features, model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records


def select_configuration(
    history: pd.DataFrame,
    stability_penalty: float,
) -> pd.DataFrame:
    selection = (
        history.groupby(["weight_decay", "epoch"])["validation_ic"]
        .agg(mean_fold_ic="mean", std_fold_ic="std", min_fold_ic="min", positive_folds=lambda x: int(x.gt(0).sum()))
        .reset_index()
    )
    selection["stability_score"] = (
        selection["mean_fold_ic"] - stability_penalty * selection["std_fold_ic"].fillna(0)
    )
    return selection.sort_values(
        ["stability_score", "mean_fold_ic", "weight_decay"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def fit_final_model(
    training: pd.DataFrame,
    weight_decay: float,
    epochs: int,
    device: torch.device,
    args: argparse.Namespace,
) -> SnapshotMLP:
    set_seed(args.seed)
    model = SnapshotMLP(len(FACTOR_COLUMNS)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=weight_decay
    )
    loss_function = nn.HuberLoss(delta=1.0)
    features, targets = frame_tensors(training, device)
    for epoch in range(1, epochs + 1):
        model.train()
        generator = torch.Generator(device=device).manual_seed(args.seed + epoch)
        permutation = torch.randperm(len(features), generator=generator, device=device)
        for start in range(0, len(features), args.batch_size):
            indices = permutation[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features[indices]), targets[indices])
            loss.backward()
            optimizer.step()
    del features, targets
    return model


def score_model(
    model: nn.Module,
    test: pd.DataFrame,
    model_name: str,
    device: torch.device,
    args: argparse.Namespace,
) -> pd.DataFrame:
    features, _ = frame_tensors(test, device)
    predictions = predict_tensor(model, features, args.batch_size)
    scored = test.loc[:, ["date", "ticker", args.target]].copy()
    scored["prediction"] = predictions
    scored["model"] = model_name
    del features
    return scored


def configuration_for_weight_decay(selection: pd.DataFrame, weight_decay: float) -> pd.Series:
    candidates = selection.loc[np.isclose(selection["weight_decay"], weight_decay)]
    if candidates.empty:
        raise ValueError(f"Baseline weight decay {weight_decay} was not in the search grid.")
    return candidates.iloc[0]


def main() -> None:
    args = parse_args()
    validation_years = [int(value) for value in parse_values(args.validation_years, int)]
    weight_decays = [float(value) for value in parse_values(args.weight_decays, float)]
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    dataset = prepare_dataset(args.dataset, args.targets, args.target)

    records = []
    for weight_decay in weight_decays:
        for validation_year in validation_years:
            training, validation = build_validation_fold(
                dataset, validation_year, args.purge_days
            )
            print(
                f"Training wd={weight_decay:g} for validation year {validation_year} "
                f"({len(training):,} rows)...",
                flush=True,
            )
            records.extend(
                train_fold(
                    training,
                    validation,
                    weight_decay,
                    device,
                    args,
                    validation_year,
                )
            )
    history = pd.DataFrame.from_records(records)
    selection = select_configuration(history, args.stability_penalty)
    selected = selection.iloc[0]
    baseline = configuration_for_weight_decay(selection, args.baseline_weight_decay)
    selected_weight_decay = float(selected["weight_decay"])
    selected_epochs = int(selected["epoch"])
    baseline_epochs = int(baseline["epoch"])
    print("\nSelected configuration")
    print(selected.to_string())
    print("\nBaseline configuration")
    print(baseline.to_string())

    test_start = pd.Timestamp(args.test_start)
    prior_dates = pd.Index(dataset.loc[dataset["date"].lt(test_start), "date"].unique()).sort_values()
    train_dates = prior_dates[:-args.purge_days] if args.purge_days else prior_dates
    full_train = dataset.loc[dataset["date"].isin(train_dates)].copy()
    test = dataset.loc[dataset["date"].ge(test_start)].copy()

    selected_model = fit_final_model(
        full_train, selected_weight_decay, selected_epochs, device, args
    )
    selected_scored = score_model(
        selected_model,
        test,
        f"mlp_tuned_wd_{selected_weight_decay:g}",
        device,
        args,
    )
    if np.isclose(selected_weight_decay, args.baseline_weight_decay) and selected_epochs == baseline_epochs:
        baseline_scored = selected_scored.copy()
        baseline_scored["model"] = f"mlp_baseline_wd_{args.baseline_weight_decay:g}"
    else:
        baseline_model = fit_final_model(
            full_train, args.baseline_weight_decay, baseline_epochs, device, args
        )
        baseline_scored = score_model(
            baseline_model,
            test,
            f"mlp_baseline_wd_{args.baseline_weight_decay:g}",
            device,
            args,
        )

    ridge = Ridge(alpha=args.ridge_alpha)
    ridge.fit(full_train[FACTOR_COLUMNS], full_train["target_zscore"])
    ridge_scored = test.loc[:, ["date", "ticker", args.target]].copy()
    ridge_scored["prediction"] = ridge.predict(test[FACTOR_COLUMNS])
    ridge_scored["model"] = "ridge"
    predictions = pd.concat([selected_scored, baseline_scored, ridge_scored], ignore_index=True)

    summaries = []
    for model_name, scored in predictions.groupby("model", sort=True):
        daily_ic = calculate_daily_ic(scored, "prediction", args.target)
        summary = robust_summary(
            daily_ic,
            model_name,
            hac_lags=20,
            block_length=20,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        summaries.append(summary)
    robust = pd.DataFrame.from_records(summaries)
    robust["selected_weight_decay"] = selected_weight_decay
    robust["selected_epochs"] = selected_epochs
    robust["baseline_epochs"] = baseline_epochs

    for path in [
        args.history_output,
        args.selection_output,
        args.predictions_output,
        args.summary_output,
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(args.history_output, index=False)
    selection.to_csv(args.selection_output, index=False)
    predictions.to_csv(args.predictions_output, index=False, compression="infer")
    robust.to_csv(args.summary_output, index=False)

    print("\nAutocorrelation-robust test IC:")
    print(
        robust.loc[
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
    print(f"\nSaved fold history to {args.history_output}")
    print(f"Saved selection table to {args.selection_output}")
    print(f"Saved robust summary to {args.summary_output}")


if __name__ == "__main__":
    main()
