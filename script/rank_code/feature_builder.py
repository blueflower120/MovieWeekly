from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SPLITS = ["train", "valid", "test"]
DEFAULT_DENSE_FEATURE_COLUMNS = [
    "prerank_score",
    "prerank_rank",
    "rule_final_score",
    "usercf_score_norm",
    "itemcf_score_norm",
    "multi_hit_bonus",
    "best_rank_bonus",
    "best_cf_rank_bonus",
    "cf_score_product",
    "recent1_match",
    "recent3_max_match",
    "recent3_avg_match",
    "recent_interest_match",
    "content_match",
    "popularity_bonus",
    "history_len",
    "high_rating_ratio",
    "genre_diversity",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build rank-stage feature tables.")
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root path. Defaults to repo root.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=SPLITS + ["all"],
        default="all",
        help="Which split to build.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_rank_features(project_root=args.project_root, split=args.split)


def build_rank_features(
    project_root: str | Path | None = None,
    split: str = "all",
) -> None:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rank_data_dir = root / "data" / "rank_data"
    rank_data_dir.mkdir(parents=True, exist_ok=True)

    selected_splits = SPLITS if split == "all" else [split]
    for current_split in selected_splits:
        feature_df = build_single_rank_feature_table(current_split, root)
        output_path = rank_data_dir / f"{current_split}_rank_features.csv"
        feature_df.to_csv(output_path, index=False)
        print(f"{current_split}_rows: {len(feature_df)}")
        print(f"{current_split}_path: {output_path}")

    config_path = rank_data_dir / "rank_feature_config.json"
    config_path.write_text(
        json.dumps(
            {"dense_feature_columns": DEFAULT_DENSE_FEATURE_COLUMNS},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"feature_config_path: {config_path}")


def build_single_rank_feature_table(
    split: str,
    project_root: Path,
) -> pd.DataFrame:
    rank_data_dir = project_root / "data" / "rank_data"
    candidate_df = pd.read_csv(rank_data_dir / f"{split}_rank_candidates.csv")
    labeled_df = pd.read_csv(rank_data_dir / f"{split}_rank_labeled.csv")
    sequence_df = pd.read_csv(rank_data_dir / f"{split}_rank_sequences.csv")

    merged_df = candidate_df.merge(
        labeled_df[["userId", "movieId", "label", "future_rating", "target_movie"]],
        on=["userId", "movieId"],
        how="left",
    )
    merged_df = merged_df.merge(
        sequence_df[["userId", "positive_history_len", "positive_history"]],
        on="userId",
        how="left",
    )

    merged_df["positive_history_len"] = merged_df["positive_history_len"].fillna(0).astype(int)
    merged_df["positive_history"] = merged_df["positive_history"].fillna("[]")
    merged_df["label"] = merged_df["label"].fillna(0).astype(int)
    merged_df["target_movie"] = merged_df["target_movie"].fillna(0).astype(int)

    merged_df["positive_history_last"] = merged_df["positive_history"].map(last_history_item)
    merged_df["positive_history_mean"] = merged_df["positive_history"].map(mean_history_item)

    required_dense_columns = list(DEFAULT_DENSE_FEATURE_COLUMNS)
    missing_columns = [column for column in required_dense_columns if column not in merged_df.columns]
    if missing_columns:
        raise ValueError(f"Missing rank dense feature columns: {missing_columns}")

    output_columns = [
        "split",
        "userId",
        "movieId",
        "label",
        "future_rating",
        "target_movie",
        "positive_history_len",
        "positive_history",
        "positive_history_last",
        "positive_history_mean",
        *required_dense_columns,
    ]
    return merged_df.loc[:, output_columns].sort_values(
        ["userId", "prerank_rank", "movieId"],
        ascending=[True, True, True],
    ).reset_index(drop=True)


def last_history_item(raw_sequence: str) -> int:
    sequence = parse_sequence(raw_sequence)
    return int(sequence[-1]) if sequence else 0


def mean_history_item(raw_sequence: str) -> float:
    sequence = parse_sequence(raw_sequence)
    return float(sum(sequence) / len(sequence)) if sequence else 0.0


def parse_sequence(raw_sequence: str) -> list[int]:
    if not isinstance(raw_sequence, str):
        return []
    try:
        parsed = ast.literal_eval(raw_sequence)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, list):
        return []
    return [int(item) for item in parsed]


if __name__ == "__main__":
    main()
