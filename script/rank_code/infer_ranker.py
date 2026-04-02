from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from script.prerank_code.data_loader import load_processed_target
from script.rank_code.din_model import DINConfig, DINRanker
from script.rank_code.evaluate import (
    evaluate_candidates,
    print_metrics,
    print_rank_summary,
    summarize_missed_topk,
    summarize_target_ranks,
)
from script.rank_code.utils import (
    build_padded_sequence_tensor,
    build_ranked_result,
    ensure_dir,
    move_batch_to_device,
    read_json,
    save_dataframe,
    write_json,
)


DEFAULT_OUTPUT_TOPK = 20
DEFAULT_BLEND_ALPHA = 0.85


class InferenceDataset(Dataset):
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DIN ranker inference.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--split", type=str, required=True, choices=["valid", "test"])
    parser.add_argument("--model-name", type=str, default="din_ranker")
    parser.add_argument("--output-topk", type=int, default=DEFAULT_OUTPUT_TOPK)
    parser.add_argument("--blend-alpha", type=float, default=DEFAULT_BLEND_ALPHA)
    parser.add_argument("--batch-size", type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    infer_ranker(
        project_root=args.project_root,
        split=args.split,
        model_name=args.model_name,
        output_topk=args.output_topk,
        blend_alpha=args.blend_alpha,
        batch_size=args.batch_size,
    )


def infer_ranker(
    project_root: str | Path | None = None,
    split: str = "valid",
    model_name: str = "din_ranker",
    output_topk: int = DEFAULT_OUTPUT_TOPK,
    blend_alpha: float = DEFAULT_BLEND_ALPHA,
    batch_size: int = 1024,
) -> None:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rank_data_dir = root / "data" / "rank_data"
    artifacts_dir = ensure_dir(rank_data_dir / "artifacts")

    checkpoint = torch.load(rank_data_dir / "model" / f"{model_name}.pt", map_location="cpu")
    model_config = checkpoint["config"]

    train_feature_df = pd.read_csv(rank_data_dir / "train_rank_features.csv")
    train_feature_df = train_feature_df[
        train_feature_df["prerank_rank"] <= int(model_config["train_topn"])
    ].copy()

    eval_feature_df = pd.read_csv(rank_data_dir / f"{split}_rank_features.csv")
    eval_feature_df = eval_feature_df[
        eval_feature_df["prerank_rank"] <= int(model_config["train_topn"])
    ].copy()
    if eval_feature_df.empty:
        raise ValueError(f"No rows found for split={split} after prerank_rank filtering.")
    max_eval_movie_id = int(eval_feature_df["movieId"].astype(int).max())
    if max_eval_movie_id >= int(model_config["item_vocab_size"]):
        raise ValueError(
            "Ranker checkpoint item_vocab_size is too small for current inference split. "
            f"max_eval_movie_id={max_eval_movie_id}, "
            f"item_vocab_size={model_config['item_vocab_size']}. "
            "Please retrain the DIN ranker."
        )

    dense_feature_columns = model_config["dense_feature_columns"]
    train_dense_df = train_feature_df[dense_feature_columns].astype(float).copy()
    eval_dense_df = eval_feature_df[dense_feature_columns].astype(float).copy()
    mean_series = train_dense_df.mean(axis=0)
    std_series = train_dense_df.std(axis=0).replace(0, 1.0)
    eval_dense_tensor = torch.tensor(
        ((eval_dense_df - mean_series) / std_series).fillna(0.0).to_numpy(),
        dtype=torch.float32,
    )

    item_ids = torch.tensor(eval_feature_df["movieId"].astype(int).tolist(), dtype=torch.long)
    history_item_ids = build_padded_sequence_tensor(
        eval_feature_df["positive_history"],
        max_len=int(model_config["seq_len"]),
        padding_value=int(model_config["padding_idx"]),
        dtype=torch.long,
    )

    dataset = InferenceDataset(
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
        (eval_feature_df["prerank_rank"].astype(float) - 1.0)
        / max(int(model_config["train_topn"]) - 1, 1)
    )
    final_score = blend_alpha * pd.Series(probability_list, index=eval_feature_df.index) + (
        1.0 - blend_alpha
    ) * prerank_norm

    result_df = eval_feature_df.loc[:, ["userId", "movieId"]].copy()
    result_df["score"] = final_score.astype(float)
    ranked_df = build_ranked_result(result_df, score_column="score")
    ranked_topk_df = ranked_df[ranked_df["rank"] <= int(output_topk)].copy().reset_index(drop=True)

    result_path = save_dataframe(ranked_topk_df, rank_data_dir / f"{split}_rank_result.csv")

    target_df = load_processed_target(split=split, project_root=root)
    metrics_df = evaluate_candidates(ranked_topk_df, target_df, topk_list=[10, output_topk])
    rank_summary = summarize_target_ranks(ranked_topk_df, target_df)
    missed_summary = summarize_missed_topk(ranked_df, target_df, topk=output_topk)

    print_metrics(metrics_df, title=f"{split.title()} Rank Metrics")
    print_rank_summary(rank_summary, title=f"{split.title()} Rank Summary")
    print_rank_summary(missed_summary, title=f"{split.title()} Missed Top{output_topk} Summary")

    metrics_payload = {
        "split": split,
        "model_name": model_name,
        "blend_alpha": float(blend_alpha),
        "output_topk": int(output_topk),
        "metrics": metrics_df.to_dict(orient="records"),
        "rank_summary": rank_summary,
        "missed_summary": missed_summary,
        "result_path": str(result_path),
    }
    metrics_path = write_json(metrics_payload, artifacts_dir / f"{split}_rank_metrics.json")

    print(f"{split}_result_path: {result_path}")
    print(f"{split}_metrics_path: {metrics_path}")


if __name__ == "__main__":
    main()
