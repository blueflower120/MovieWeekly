from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from script.rank_code.din_model import DINConfig, DINRanker
from script.rank_code.utils import (
    build_padded_sequence_tensor,
    build_tensor,
    ensure_dir,
    move_batch_to_device,
    read_json,
    write_json,
)


DEFAULT_TRAIN_TOPN = 250
DEFAULT_SEQ_LEN = 30
DEFAULT_BATCH_SIZE = 1024
DEFAULT_EPOCHS = 7
DEFAULT_LR = 8e-4
DEFAULT_EMBED_DIM = 80
DEFAULT_DROPOUT = 0.1
DEFAULT_HIDDEN_DIMS = (192, 96, 48)
DEFAULT_PADDING_IDX = 0


class RankDataset(Dataset):
    def __init__(
        self,
        item_ids: torch.Tensor,
        history_item_ids: torch.Tensor,
        dense_features: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> None:
        self.item_ids = item_ids
        self.history_item_ids = history_item_ids
        self.dense_features = dense_features
        self.labels = labels
        self.sample_weights = sample_weights

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "item_ids": self.item_ids[index],
            "history_item_ids": self.history_item_ids[index],
            "dense_features": self.dense_features[index],
            "labels": self.labels[index],
            "sample_weights": self.sample_weights[index],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch DIN ranker.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--train-topn", type=int, default=DEFAULT_TRAIN_TOPN)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LR)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--model-name", type=str, default="din_ranker")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_ranker(
        project_root=args.project_root,
        train_topn=args.train_topn,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        model_name=args.model_name,
    )


def train_ranker(
    project_root: str | Path | None = None,
    train_topn: int = DEFAULT_TRAIN_TOPN,
    seq_len: int = DEFAULT_SEQ_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LR,
    embedding_dim: int = DEFAULT_EMBED_DIM,
    dropout: float = DEFAULT_DROPOUT,
    model_name: str = "din_ranker",
) -> None:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rank_data_dir = root / "data" / "rank_data"
    model_dir = ensure_dir(rank_data_dir / "model")
    artifacts_dir = ensure_dir(rank_data_dir / "artifacts")

    train_df = pd.read_csv(rank_data_dir / "train_rank_features.csv")
    train_df = train_df[train_df["prerank_rank"] <= int(train_topn)].copy().reset_index(drop=True)
    if train_df.empty:
        raise ValueError("No training rows found after topn filtering.")

    dense_feature_columns = read_json(rank_data_dir / "rank_feature_config.json")["dense_feature_columns"]
    sample_weight = build_sample_weight(train_df)

    item_vocab_size = infer_item_vocab_size(root, train_df)
    item_ids = build_tensor(train_df["movieId"].astype(int), dtype=torch.long)
    history_item_ids = build_padded_sequence_tensor(
        train_df["positive_history"],
        max_len=seq_len,
        padding_value=DEFAULT_PADDING_IDX,
        dtype=torch.long,
    )
    dense_features = build_dense_tensor(train_df, dense_feature_columns)
    labels = build_tensor(train_df["label"].astype(float), dtype=torch.float32)
    sample_weight_tensor = build_tensor(sample_weight, dtype=torch.float32)

    dataset = RankDataset(
        item_ids=item_ids,
        history_item_ids=history_item_ids,
        dense_features=dense_features,
        labels=labels,
        sample_weights=sample_weight_tensor,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DINRanker(
        DINConfig(
            item_vocab_size=item_vocab_size,
            dense_feature_dim=len(dense_feature_columns),
            embedding_dim=embedding_dim,
            mlp_hidden_dims=DEFAULT_HIDDEN_DIMS,
            dropout=dropout,
            padding_idx=DEFAULT_PADDING_IDX,
        )
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    train_loss_history: list[float] = []
    for epoch in range(1, epochs + 1):
        epoch_loss = train_one_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
        )
        train_loss_history.append(epoch_loss)
        print(f"epoch={epoch} train_loss={epoch_loss:.6f}")

    train_auc = evaluate_train_auc(
        model=model,
        dataset=dataset,
        batch_size=batch_size,
        device=device,
    )

    model_path = model_dir / f"{model_name}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "item_vocab_size": item_vocab_size,
                "dense_feature_dim": len(dense_feature_columns),
                "embedding_dim": embedding_dim,
                "mlp_hidden_dims": list(DEFAULT_HIDDEN_DIMS),
                "dropout": dropout,
                "padding_idx": DEFAULT_PADDING_IDX,
                "seq_len": seq_len,
                "train_topn": train_topn,
                "dense_feature_columns": dense_feature_columns,
            },
        },
        model_path,
    )

    train_config = {
        "model_name": model_name,
        "model_path": str(model_path),
        "train_rows": int(len(train_df)),
        "positive_rows": int((train_df["label"] == 1).sum()),
        "negative_rows": int((train_df["label"] == 0).sum()),
        "train_topn": int(train_topn),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "embedding_dim": int(embedding_dim),
        "dropout": float(dropout),
        "dense_feature_columns": dense_feature_columns,
        "train_auc": float(train_auc),
        "train_loss_history": train_loss_history,
    }
    config_path = write_json(train_config, artifacts_dir / "train_rank_config.json")

    print(f"train_rows: {len(train_df)}")
    print(f"positive_rows: {(train_df['label'] == 1).sum()}")
    print(f"negative_rows: {(train_df['label'] == 0).sum()}")
    print(f"train_auc: {train_auc:.6f}")
    print(f"model_path: {model_path}")
    print(f"train_config_path: {config_path}")


def build_sample_weight(train_df: pd.DataFrame) -> list[float]:
    sample_weight: list[float] = []
    for row in train_df.itertuples(index=False):
        future_rating = getattr(row, "future_rating", None)
        rating_value = None if pd.isna(future_rating) else float(future_rating)

        if int(row.prerank_rank) <= 20:
            rank_weight = 2.2
        elif int(row.prerank_rank) <= 50:
            rank_weight = 1.7
        elif int(row.prerank_rank) <= 100:
            rank_weight = 1.3
        else:
            rank_weight = 1.0

        if int(row.target_movie) == 1 or (rating_value is not None and rating_value >= 5.0):
            base_weight = 10.0
        elif int(row.label) == 1:
            base_weight = 4.5
        elif rating_value is not None and rating_value < 3.0:
            base_weight = 1.6
        else:
            base_weight = 1.0

        sample_weight.append(base_weight * rank_weight)
    return sample_weight


def infer_item_vocab_size(project_root: Path, train_df: pd.DataFrame) -> int:
    candidate_max = int(train_df["movieId"].astype(int).max())
    history_max = 0
    for raw_sequence in train_df["positive_history"].tolist():
        try:
            sequence = json.loads(raw_sequence)
        except json.JSONDecodeError:
            sequence = []
        if sequence:
            history_max = max(history_max, max(int(item) for item in sequence))

    global_movie_max = 0
    for split_name in ["train", "valid", "test"]:
        feature_path = project_root / "data" / "rank_data" / f"{split_name}_rank_features.csv"
        if feature_path.exists():
            split_df = pd.read_csv(feature_path, usecols=["movieId"])
            if not split_df.empty:
                global_movie_max = max(global_movie_max, int(split_df["movieId"].astype(int).max()))

    return max(candidate_max, history_max, global_movie_max) + 1


def build_dense_tensor(train_df: pd.DataFrame, dense_feature_columns: list[str]) -> torch.Tensor:
    dense_df = train_df[dense_feature_columns].astype(float).copy()
    mean_series = dense_df.mean(axis=0)
    std_series = dense_df.std(axis=0).replace(0, 1.0)
    normalized_df = ((dense_df - mean_series) / std_series).fillna(0.0)
    return torch.tensor(normalized_df.to_numpy(), dtype=torch.float32)


def train_one_epoch(
    model: DINRanker,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_weight = 0.0

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(
            item_ids=batch["item_ids"],
            history_item_ids=batch["history_item_ids"],
            dense_features=batch["dense_features"],
        )
        loss = loss_fn(logits, batch["labels"])
        weighted_loss = (loss * batch["sample_weights"]).sum() / batch["sample_weights"].sum().clamp_min(1e-12)
        weighted_loss.backward()
        optimizer.step()

        batch_weight = float(batch["sample_weights"].sum().item())
        total_loss += float(weighted_loss.item()) * batch_weight
        total_weight += batch_weight

    return total_loss / max(total_weight, 1e-12)


@torch.no_grad()
def evaluate_train_auc(
    model: DINRanker,
    dataset: RankDataset,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_scores: list[float] = []
    all_labels: list[float] = []
    all_weights: list[float] = []
    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        probs = model.predict_proba(
            item_ids=batch["item_ids"],
            history_item_ids=batch["history_item_ids"],
            dense_features=batch["dense_features"],
        )
        all_scores.extend(probs.cpu().tolist())
        all_labels.extend(batch["labels"].cpu().tolist())
        all_weights.extend(batch["sample_weights"].cpu().tolist())

    if len(set(int(label) for label in all_labels)) < 2:
        return 0.0
    return float(roc_auc_score(all_labels, all_scores, sample_weight=all_weights))


if __name__ == "__main__":
    main()
