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
from mlp_ic import calculate_daily_ic, prepare_dataset
from qar.factors import FACTOR_COLUMNS


class SimpleLSTM(nn.Module):
    """One-layer LSTM using the final hidden state as the stock score."""

    def __init__(self, input_size: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        states, _ = self.lstm(features)
        return self.head(self.norm(states[:, -1])).squeeze(-1)


class SimpleTransformer(nn.Module):
    """One-block Transformer encoder over a stock's trailing factor snapshots."""

    def __init__(
        self,
        input_size: int,
        sequence_length: int,
        model_size: int,
        heads: int,
        feedforward_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, model_size)
        self.position = nn.Parameter(torch.empty(1, sequence_length, model_size))
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=model_size,
            nhead=heads,
            dim_feedforward=feedforward_size,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(model_size)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(model_size, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        states = self.input_projection(features) + self.position
        states = self.encoder(states)
        return self.head(self.norm(states[:, -1])).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare simple LSTM and Transformer factor-sequence models by out-of-sample IC."
    )
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/sp500_current/model_dataset_20d.csv.gz")
    )
    parser.add_argument("--targets", type=Path, default=Path("data/sp500_current/targets.csv.gz"))
    parser.add_argument("--target", default="forward_return_20d")
    parser.add_argument("--sequence-length", type=int, default=20)
    parser.add_argument("--validation-years", default="2021,2022,2023")
    parser.add_argument("--test-start", default="2024-01-31")
    parser.add_argument("--purge-days", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-feedforward-size", type=int, default=64)
    parser.add_argument("--stability-penalty", type=float, default=0.5)
    parser.add_argument("--ridge-alpha", type=float, default=16_000_000)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--mlp-predictions",
        type=Path,
        default=Path("reports/sp500_current_mlp_ic_tuned_20d_predictions.csv.gz"),
    )
    parser.add_argument(
        "--history-output",
        type=Path,
        default=Path("reports/sp500_current_sequence_model_folds.csv"),
    )
    parser.add_argument(
        "--selection-output",
        type=Path,
        default=Path("reports/sp500_current_sequence_model_selection.csv"),
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("reports/sp500_current_sequence_model_predictions.csv.gz"),
    )
    parser.add_argument(
        "--daily-ic-output",
        type=Path,
        default=Path("reports/sp500_current_sequence_model_daily_ic.csv.gz"),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("reports/sp500_current_sequence_model_robust_summary.csv"),
    )
    parser.add_argument(
        "--comparison-output",
        type=Path,
        default=Path("reports/sp500_current_sequence_model_paired_comparisons.csv"),
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_sequence_indices(dataset: pd.DataFrame, length: int) -> tuple[np.ndarray, np.ndarray]:
    if length < 2:
        raise ValueError("sequence-length must be at least 2.")
    sequences = np.full((len(dataset), length), -1, dtype=np.int64)
    valid = np.zeros(len(dataset), dtype=bool)
    for positions in dataset.groupby("ticker", sort=False).indices.values():
        positions = np.sort(np.asarray(positions, dtype=np.int64))
        if len(positions) < length:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(positions, length)
        endpoints = positions[length - 1 :]
        sequences[endpoints] = windows
        valid[endpoints] = True
    return sequences, valid


def make_model(name: str, args: argparse.Namespace) -> nn.Module:
    if name == "lstm":
        return SimpleLSTM(len(FACTOR_COLUMNS), args.hidden_size, args.dropout)
    if name == "transformer":
        return SimpleTransformer(
            len(FACTOR_COLUMNS),
            args.sequence_length,
            args.hidden_size,
            args.transformer_heads,
            args.transformer_feedforward_size,
            args.dropout,
        )
    raise ValueError(f"Unknown model {name!r}.")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def row_splits(
    dataset: pd.DataFrame,
    valid_sequence: np.ndarray,
    validation_years: list[int],
    test_start: pd.Timestamp,
    purge_days: int,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray, np.ndarray]:
    unique_dates = pd.DatetimeIndex(dataset["date"].unique()).sort_values()
    date_codes = np.searchsorted(unique_dates.values, dataset["date"].to_numpy())
    folds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for year in validation_years:
        validation_date_codes = np.flatnonzero(unique_dates.year == year)
        if not len(validation_date_codes):
            raise ValueError(f"No validation dates for {year}.")
        first_code = int(validation_date_codes[0])
        last_training_code = first_code - purge_days - 1
        train_rows = np.flatnonzero(valid_sequence & (date_codes <= last_training_code))
        validation_rows = np.flatnonzero(valid_sequence & np.isin(date_codes, validation_date_codes))
        folds[year] = (train_rows, validation_rows)

    first_test_code = int(np.searchsorted(unique_dates.values, test_start.to_datetime64()))
    last_full_train_code = first_test_code - purge_days - 1
    full_train_sequence_rows = np.flatnonzero(valid_sequence & (date_codes <= last_full_train_code))
    full_train_snapshot_rows = np.flatnonzero(date_codes <= last_full_train_code)
    test_rows = np.flatnonzero(valid_sequence & (date_codes >= first_test_code))
    return folds, full_train_sequence_rows, full_train_snapshot_rows, test_rows


def batch_predictions(
    model: nn.Module,
    rows: torch.Tensor,
    feature_bank: torch.Tensor,
    sequence_bank: torch.Tensor,
    batch_size: int,
) -> np.ndarray:
    output = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size * 2):
            batch_rows = rows[start : start + batch_size * 2]
            sequences = feature_bank[sequence_bank[batch_rows]]
            output.append(model(sequences).float().cpu().numpy())
    return np.concatenate(output)


def score_rows(
    dataset: pd.DataFrame,
    rows: np.ndarray,
    predictions: np.ndarray,
    target: str,
) -> tuple[float, pd.DataFrame]:
    scored = dataset.iloc[rows][["date", "ticker", target]].copy()
    scored["prediction"] = predictions
    daily_ic = calculate_daily_ic(scored, "prediction", target)
    return float(daily_ic["ic"].mean()), scored


def fit_fold(
    model_name: str,
    train_rows_np: np.ndarray,
    validation_rows_np: np.ndarray,
    validation_year: int,
    dataset: pd.DataFrame,
    feature_bank: torch.Tensor,
    target_bank: torch.Tensor,
    sequence_bank: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> list[dict[str, float | int | str]]:
    set_seed(args.seed)
    model = make_model(model_name, args).to(device)
    parameters = parameter_count(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.HuberLoss(delta=1.0)
    train_rows = torch.as_tensor(train_rows_np, dtype=torch.long, device=device)
    validation_rows = torch.as_tensor(validation_rows_np, dtype=torch.long, device=device)
    records: list[dict[str, float | int | str]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        generator = torch.Generator(device=device).manual_seed(args.seed + epoch)
        order = torch.randperm(len(train_rows), generator=generator, device=device)
        total_loss = 0.0
        observations = 0
        for start in range(0, len(train_rows), args.batch_size):
            batch_rows = train_rows[order[start : start + args.batch_size]]
            features = feature_bank[sequence_bank[batch_rows]]
            targets = target_bank[batch_rows]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features), targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_rows)
            observations += len(batch_rows)
        predictions = batch_predictions(
            model, validation_rows, feature_bank, sequence_bank, args.batch_size
        )
        validation_ic, _ = score_rows(
            dataset, validation_rows_np, predictions, args.target
        )
        records.append(
            {
                "model": model_name,
                "validation_year": validation_year,
                "epoch": epoch,
                "training_loss": total_loss / observations,
                "validation_ic": validation_ic,
                "training_rows": len(train_rows_np),
                "validation_rows": len(validation_rows_np),
                "parameters": parameters,
            }
        )
        print(
            f"  {model_name}, year={validation_year}, epoch={epoch:2d}: "
            f"loss={total_loss / observations:.6f}, IC={validation_ic:+.6f}",
            flush=True,
        )
    del model, optimizer, train_rows, validation_rows
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records


def select_epochs(history: pd.DataFrame, stability_penalty: float) -> pd.DataFrame:
    selection = (
        history.groupby(["model", "epoch"])["validation_ic"]
        .agg(
            mean_fold_ic="mean",
            std_fold_ic="std",
            min_fold_ic="min",
            positive_folds=lambda values: int(values.gt(0).sum()),
        )
        .reset_index()
    )
    selection["stability_score"] = (
        selection["mean_fold_ic"] - stability_penalty * selection["std_fold_ic"]
    )
    selection["selected"] = False
    for model_name, group in selection.groupby("model"):
        best_index = group.sort_values(
            ["stability_score", "mean_fold_ic"], ascending=[False, False]
        ).index[0]
        selection.loc[best_index, "selected"] = True
    return selection.sort_values(
        ["model", "selected", "stability_score"], ascending=[True, False, False]
    ).reset_index(drop=True)


def fit_final(
    model_name: str,
    epochs: int,
    train_rows_np: np.ndarray,
    feature_bank: torch.Tensor,
    target_bank: torch.Tensor,
    sequence_bank: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> nn.Module:
    set_seed(args.seed)
    model = make_model(model_name, args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    loss_function = nn.HuberLoss(delta=1.0)
    train_rows = torch.as_tensor(train_rows_np, dtype=torch.long, device=device)
    for epoch in range(1, epochs + 1):
        model.train()
        generator = torch.Generator(device=device).manual_seed(args.seed + epoch)
        order = torch.randperm(len(train_rows), generator=generator, device=device)
        for start in range(0, len(train_rows), args.batch_size):
            batch_rows = train_rows[order[start : start + args.batch_size]]
            features = feature_bank[sequence_bank[batch_rows]]
            targets = target_bank[batch_rows]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features), targets)
            loss.backward()
            optimizer.step()
        print(f"  final {model_name}, epoch={epoch}/{epochs}", flush=True)
    del optimizer, train_rows
    return model


def load_mlp_predictions(path: Path, target: str) -> pd.DataFrame:
    mlp = pd.read_csv(path, parse_dates=["date"])
    required = ["date", "ticker", "prediction"]
    missing = [column for column in required if column not in mlp.columns]
    if missing:
        raise ValueError(f"{path} is missing {missing}.")
    if target not in mlp:
        if "actual_return" not in mlp:
            raise ValueError(f"{path} has neither {target} nor actual_return.")
        mlp[target] = mlp["actual_return"]
    mlp = mlp[["date", "ticker", target, "prediction"]].copy()
    mlp["model"] = "mlp"
    return mlp


def matched_predictions(frames: list[pd.DataFrame]) -> pd.DataFrame:
    keys = frames[0][["date", "ticker"]].drop_duplicates()
    for frame in frames[1:]:
        keys = keys.merge(frame[["date", "ticker"]].drop_duplicates(), on=["date", "ticker"])
    matched = []
    for frame in frames:
        matched.append(keys.merge(frame, on=["date", "ticker"], validate="one_to_one"))
    return pd.concat(matched, ignore_index=True)


def main() -> None:
    args = parse_args()
    if args.hidden_size % args.transformer_heads:
        raise ValueError("hidden-size must be divisible by transformer-heads.")
    validation_years = [int(value.strip()) for value in args.validation_years.split(",")]
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.set_float32_matmul_precision("high")

    dataset = prepare_dataset(args.dataset, args.targets, args.target)
    print(f"Prepared {len(dataset):,} rows; constructing {args.sequence_length}-day histories...")
    sequence_indices, valid_sequence = build_sequence_indices(dataset, args.sequence_length)
    folds, full_train_rows, ridge_train_rows, test_rows = row_splits(
        dataset,
        valid_sequence,
        validation_years,
        pd.Timestamp(args.test_start),
        args.purge_days,
    )
    print(
        f"Complete sequences: {valid_sequence.sum():,}; final train: {len(full_train_rows):,}; "
        f"test: {len(test_rows):,}"
    )

    feature_bank = torch.as_tensor(
        dataset[FACTOR_COLUMNS].to_numpy(dtype=np.float32), dtype=torch.float32, device=device
    )
    target_bank = torch.as_tensor(
        dataset["target_zscore"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device
    )
    sequence_bank = torch.as_tensor(sequence_indices, dtype=torch.long, device=device)
    del sequence_indices

    history_records = []
    for model_name in ["lstm", "transformer"]:
        probe = make_model(model_name, args)
        print(f"\n{model_name.upper()}: {parameter_count(probe):,} trainable parameters")
        del probe
        for year, (train_rows, validation_rows) in folds.items():
            print(
                f"Training {model_name} for validation year {year} "
                f"({len(train_rows):,} train rows)...",
                flush=True,
            )
            history_records.extend(
                fit_fold(
                    model_name,
                    train_rows,
                    validation_rows,
                    year,
                    dataset,
                    feature_bank,
                    target_bank,
                    sequence_bank,
                    device,
                    args,
                )
            )

    history = pd.DataFrame.from_records(history_records)
    selection = select_epochs(history, args.stability_penalty)
    selected = selection.loc[selection["selected"]].sort_values("model")
    print("\nSelected epochs from pre-test folds:")
    print(selected.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    sequence_frames = []
    test_rows_tensor = torch.as_tensor(test_rows, dtype=torch.long, device=device)
    for selected_row in selected.itertuples(index=False):
        model_name = str(selected_row.model)
        epochs = int(selected_row.epoch)
        model = fit_final(
            model_name,
            epochs,
            full_train_rows,
            feature_bank,
            target_bank,
            sequence_bank,
            device,
            args,
        )
        predictions = batch_predictions(
            model, test_rows_tensor, feature_bank, sequence_bank, args.batch_size
        )
        _, scored = score_rows(dataset, test_rows, predictions, args.target)
        scored["model"] = model_name
        sequence_frames.append(scored)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ridge = Ridge(alpha=args.ridge_alpha)
    ridge.fit(
        dataset.iloc[ridge_train_rows][FACTOR_COLUMNS],
        dataset.iloc[ridge_train_rows]["target_zscore"],
    )
    ridge_scored = dataset.iloc[test_rows][["date", "ticker", args.target]].copy()
    ridge_scored["prediction"] = ridge.predict(dataset.iloc[test_rows][FACTOR_COLUMNS])
    ridge_scored["model"] = "ridge"
    mlp_scored = load_mlp_predictions(args.mlp_predictions, args.target)
    predictions = matched_predictions([*sequence_frames, mlp_scored, ridge_scored])

    daily_frames = []
    summary_records = []
    for model_name, scored in predictions.groupby("model", sort=True):
        daily = calculate_daily_ic(scored, "prediction", args.target)
        daily["model"] = model_name
        daily_frames.append(daily)
        summary_records.append(
            robust_summary(
                daily,
                model_name,
                hac_lags=20,
                block_length=20,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed,
            )
        )
    daily_ic = pd.concat(daily_frames, ignore_index=True)
    summary = pd.DataFrame.from_records(summary_records)
    summary["sequence_length"] = args.sequence_length
    summary["weight_decay"] = args.weight_decay

    daily_wide = daily_ic.pivot(index="date", columns="model", values="ic")
    comparison_records = []
    for sequence_model in ["lstm", "transformer"]:
        for benchmark in ["mlp", "ridge"]:
            delta = pd.DataFrame(
                {"date": daily_wide.index, "ic": daily_wide[sequence_model] - daily_wide[benchmark]}
            )
            comparison_records.append(
                robust_summary(
                    delta,
                    f"{sequence_model}_minus_{benchmark}",
                    hac_lags=20,
                    block_length=20,
                    bootstrap_samples=args.bootstrap_samples,
                    seed=args.seed,
                )
            )
    comparisons = pd.DataFrame.from_records(comparison_records)

    for path in [
        args.history_output,
        args.selection_output,
        args.predictions_output,
        args.daily_ic_output,
        args.summary_output,
        args.comparison_output,
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(args.history_output, index=False)
    selection.to_csv(args.selection_output, index=False)
    predictions.to_csv(args.predictions_output, index=False, compression="infer")
    daily_ic.to_csv(args.daily_ic_output, index=False, compression="infer")
    summary.to_csv(args.summary_output, index=False)
    comparisons.to_csv(args.comparison_output, index=False)

    columns = [
        "model",
        "mean_ic",
        "effective_observations_20_lags",
        "newey_west_t_stat",
        "bootstrap_ci_2_5",
        "bootstrap_ci_97_5",
    ]
    print("\nMatched-sample, autocorrelation-robust test IC:")
    print(summary[columns].to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nPaired daily-IC differences:")
    print(
        comparisons[columns].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print(f"\nSaved training history to {args.history_output}")
    print(f"Saved robust summary to {args.summary_output}")


if __name__ == "__main__":
    main()
