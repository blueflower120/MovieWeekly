from __future__ import annotations

import os
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from script.rank_code.din_model import DINConfig, DINRanker
from script.rank_code.utils import build_padded_sequence_tensor, move_batch_to_device
from script.service_code.online_history_builder import build_online_positive_history_sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class OnlineInferenceDataset(Dataset):
    def __init__(
        self,
        item_ids: torch.Tensor,
        history_item_ids: torch.Tensor,
        dense_features: torch.Tensor,
    ) -> None:
        self.item_ids = item_ids
        self.history_item_ids = history_item_ids
        self.dense_features = dense_features

    def __len__(self) -> int:
        return int(self.item_ids.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "item_ids": self.item_ids[index],
            "history_item_ids": self.history_item_ids[index],
            "dense_features": self.dense_features[index],
        }


def run_online_rank(
    prerank_ranked_df: pd.DataFrame,
    online_history_df: pd.DataFrame,
    project_root: str | Path | None = None,
    rank_topk: int = 20,
    model_name: str = "din_ranker",
    batch_size: int = 1024,
    blend_alpha: float = 0.85,
) -> pd.DataFrame:
    if prerank_ranked_df.empty:
        return pd.DataFrame()

    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rank_data_dir = root / "data" / "rank_data"
    checkpoint = torch.load(rank_data_dir / "model" / f"{model_name}.pt", map_location="cpu")
    model_config = checkpoint["config"]

    rank_feature_df = build_online_rank_feature_table(
        prerank_ranked_df=prerank_ranked_df,
        online_history_df=online_history_df,
    )
    rank_feature_df = rank_feature_df[
        rank_feature_df["prerank_rank"] <= int(model_config["train_topn"])
    ].copy()
    if rank_feature_df.empty:
        return pd.DataFrame()

    max_eval_movie_id = int(rank_feature_df["movieId"].astype(int).max())
    if max_eval_movie_id >= int(model_config["item_vocab_size"]):
        raise ValueError(
            "DIN checkpoint item_vocab_size is too small for current online inference. "
            f"max_eval_movie_id={max_eval_movie_id}, "
            f"item_vocab_size={model_config['item_vocab_size']}."
        )

    train_feature_df = pd.read_csv(rank_data_dir / "train_rank_features.csv")
    train_feature_df = train_feature_df[
        train_feature_df["prerank_rank"] <= int(model_config["train_topn"])
    ].copy()

    dense_feature_columns = model_config["dense_feature_columns"]
    train_dense_df = train_feature_df[dense_feature_columns].astype(float).copy()
    eval_dense_df = rank_feature_df[dense_feature_columns].astype(float).copy()
    mean_series = train_dense_df.mean(axis=0)
    std_series = train_dense_df.std(axis=0).replace(0, 1.0)

    eval_dense_tensor = torch.tensor(
        ((eval_dense_df - mean_series) / std_series).fillna(0.0).to_numpy(),
        dtype=torch.float32,
    )
    item_ids = torch.tensor(rank_feature_df["movieId"].astype(int).tolist(), dtype=torch.long)
    history_item_ids = build_padded_sequence_tensor(
        rank_feature_df["positive_history"],
        max_len=int(model_config["seq_len"]),
        padding_value=int(model_config["padding_idx"]),
        dtype=torch.long,
    )

    dataset = OnlineInferenceDataset(
        item_ids=item_ids,
        history_item_ids=history_item_ids,
        dense_features=eval_dense_tensor,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DINRanker(
        DINConfig(
            item_vocab_size=int(model_config["item_vocab_size"]),
            dense_feature_dim=int(model_config["dense_feature_dim"]),
            embedding_dim=int(model_config["embedding_dim"]),
            mlp_hidden_dims=tuple(model_config["mlp_hidden_dims"]),
            dropout=float(model_config["dropout"]),
            padding_idx=int(model_config["padding_idx"]),
        )
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    probability_list: list[float] = []
    with torch.no_grad():
        for batch in dataloader:
            batch = move_batch_to_device(batch, device)
            probs = model.predict_proba(
                item_ids=batch["item_ids"],
                history_item_ids=batch["history_item_ids"],
                dense_features=batch["dense_features"],
            )
            probability_list.extend(probs.cpu().tolist())

    prerank_norm = 1.0 - (
        (rank_feature_df["prerank_rank"].astype(float) - 1.0)
        / max(int(model_config["train_topn"]) - 1, 1)
    )
    final_score = blend_alpha * pd.Series(probability_list, index=rank_feature_df.index) + (
        1.0 - blend_alpha
    ) * prerank_norm

    ranked_df = rank_feature_df.copy()
    ranked_df["rank_score"] = final_score.astype(float)
    ranked_df = ranked_df.sort_values(
        by=["userId", "rank_score", "movieId"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    ranked_df["rank_rank"] = ranked_df.groupby("userId").cumcount() + 1
    return ranked_df[ranked_df["rank_rank"] <= int(rank_topk)].copy()


def build_online_rank_feature_table(
    prerank_ranked_df: pd.DataFrame,
    online_history_df: pd.DataFrame,
) -> pd.DataFrame:
    positive_history = build_online_positive_history_sequence(online_history_df, max_len=30)
    feature_df = prerank_ranked_df.copy()
    feature_df = feature_df.rename(columns={"rank": "prerank_rank", "score": "prerank_score"})
    feature_df["split"] = "online"
    feature_df["label"] = 0
    feature_df["future_rating"] = 0.0
    feature_df["target_movie"] = 0
    feature_df["positive_history_len"] = len(positive_history)
    feature_df["positive_history"] = str(positive_history)
    feature_df["positive_history_last"] = int(positive_history[-1]) if positive_history else 0
    feature_df["positive_history_mean"] = (
        float(sum(positive_history) / len(positive_history)) if positive_history else 0.0
    )
    return feature_df
