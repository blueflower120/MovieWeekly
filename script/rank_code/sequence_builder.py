from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.prerank_code.data_loader import (  # noqa: E402
    load_processed_history,
    load_train_history,
)


SPLITS = ["train", "valid", "test"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build rank-stage user history sequences.")
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root path. Defaults to repo root.",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=50,
        help="Maximum sequence length kept in output.",
    )
    parser.add_argument(
        "--positive-threshold",
        type=float,
        default=4.0,
        help="Rating threshold for positive-history sequence.",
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
    build_rank_sequences(
        project_root=args.project_root,
        max_len=args.max_len,
        positive_threshold=args.positive_threshold,
        split=args.split,
    )


def build_rank_sequences(
    project_root: str | Path | None = None,
    max_len: int = 50,
    positive_threshold: float = 4.0,
    split: str = "all",
) -> None:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rank_data_dir = root / "data" / "rank_data"
    rank_data_dir.mkdir(parents=True, exist_ok=True)

    selected_splits = SPLITS if split == "all" else [split]
    for current_split in selected_splits:
        sequence_df = build_single_sequence_dataset(
            split=current_split,
            project_root=root,
            max_len=max_len,
            positive_threshold=positive_threshold,
        )
        output_path = rank_data_dir / f"{current_split}_rank_sequences.csv"
        sequence_df.to_csv(output_path, index=False)
        print(f"{current_split}_rows: {len(sequence_df)}")
        print(f"{current_split}_path: {output_path}")


def build_single_sequence_dataset(
    split: str,
    project_root: Path,
    max_len: int,
    positive_threshold: float,
) -> pd.DataFrame:
    history_df = load_history_by_split(split=split, project_root=project_root)
    history_df = history_df.sort_values(["userId", "timestamp", "movieId"]).copy()

    sequence_rows: list[dict[str, object]] = []
    for user_id, user_history_df in history_df.groupby("userId", sort=False):
        positive_history = user_history_df.loc[
            user_history_df["rating"] >= float(positive_threshold),
            "movieId",
        ].astype(int).tolist()

        sequence_rows.append(
            {
                "split": split,
                "userId": int(user_id),
                "positive_history_len": len(positive_history),
                "positive_history": dumps_sequence(positive_history[-max_len:]),
            }
        )

    return pd.DataFrame(sequence_rows).sort_values("userId").reset_index(drop=True)


def load_history_by_split(split: str, project_root: Path) -> pd.DataFrame:
    if split == "train":
        history_df = load_train_history(project_root).copy()
        history_df = history_df.rename(columns={"pseudo_userId": "userId"})
    elif split in {"valid", "test"}:
        history_df = load_processed_history(split=split, project_root=project_root).copy()
    else:
        raise ValueError(f"Unsupported split: {split}")

    required_columns = {"userId", "movieId", "rating", "timestamp"}
    missing_columns = required_columns.difference(history_df.columns)
    if missing_columns:
        raise ValueError(f"History DataFrame missing columns: {sorted(missing_columns)}")

    return history_df.loc[:, ["userId", "movieId", "rating", "timestamp"]].copy()


def dumps_sequence(sequence: list[int]) -> str:
    return json.dumps([int(movie_id) for movie_id in sequence], ensure_ascii=False)


if __name__ == "__main__":
    main()
