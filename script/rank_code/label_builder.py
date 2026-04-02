from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.prerank_code.data_loader import (  # noqa: E402
    load_processed_target,
    load_train_future_labels,
    load_train_slices,
)


SPLITS = ["train", "valid", "test"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build rank-stage labels for candidates.")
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
    parser.add_argument(
        "--label-mode",
        type=str,
        default="future_ge4_binary",
        help="Reserved for compatibility. Only future_ge4_binary is supported.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_rank_labels(
        project_root=args.project_root,
        split=args.split,
        label_mode=args.label_mode,
    )


def build_rank_labels(
    project_root: str | Path | None = None,
    split: str = "all",
    label_mode: str = "future_ge4_binary",
) -> None:
    if label_mode != "future_ge4_binary":
        raise ValueError("Only future_ge4_binary label mode is supported.")

    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rank_data_dir = root / "data" / "rank_data"
    rank_data_dir.mkdir(parents=True, exist_ok=True)

    selected_splits = SPLITS if split == "all" else [split]
    for current_split in selected_splits:
        labeled_df = build_single_labeled_dataset(
            split=current_split,
            project_root=root,
            label_mode=label_mode,
        )
        output_path = rank_data_dir / f"{current_split}_rank_labeled.csv"
        labeled_df.to_csv(output_path, index=False)
        print(f"{current_split}_rows: {len(labeled_df)}")
        print(f"{current_split}_positive_label_rows: {(labeled_df['label'] > 0).sum()}")
        print(f"{current_split}_path: {output_path}")


def build_single_labeled_dataset(
    split: str,
    project_root: Path,
    label_mode: str,
) -> pd.DataFrame:
    candidate_df = pd.read_csv(project_root / "data" / "rank_data" / f"{split}_rank_candidates.csv")
    candidate_df = candidate_df.copy()

    if split == "train":
        rating_map = build_train_future_rating_map(project_root)
        target_map = build_train_target_map(project_root)
        candidate_df["future_rating"] = [
            rating_map.get((int(user_id), int(movie_id)))
            for user_id, movie_id in zip(candidate_df["userId"], candidate_df["movieId"])
        ]
        candidate_df["target_movie"] = [
            1 if (int(user_id), int(movie_id)) in target_map else 0
            for user_id, movie_id in zip(candidate_df["userId"], candidate_df["movieId"])
        ]
    elif split in {"valid", "test"}:
        target_df = load_processed_target(split=split, project_root=project_root)
        target_map = {
            (int(row.userId), int(row.movieId))
            for row in target_df.itertuples(index=False)
        }
        candidate_df["future_rating"] = [
            5.0 if (int(user_id), int(movie_id)) in target_map else None
            for user_id, movie_id in zip(candidate_df["userId"], candidate_df["movieId"])
        ]
        candidate_df["target_movie"] = [
            1 if (int(user_id), int(movie_id)) in target_map else 0
            for user_id, movie_id in zip(candidate_df["userId"], candidate_df["movieId"])
        ]
    else:
        raise ValueError(f"Unsupported split: {split}")

    candidate_df["label"] = candidate_df.apply(
        lambda row: assign_label(
            future_rating=row["future_rating"],
            target_movie=int(row["target_movie"]),
        ),
        axis=1,
    )
    return candidate_df


def build_train_future_rating_map(project_root: Path) -> dict[tuple[int, int], float]:
    future_df = load_train_future_labels(project_root).copy()
    future_df = future_df.rename(columns={"pseudo_userId": "userId"})
    future_df = future_df.groupby(["userId", "movieId"], as_index=False)["rating"].max()
    return {
        (int(row.userId), int(row.movieId)): float(row.rating)
        for row in future_df.itertuples(index=False)
    }


def build_train_target_map(project_root: Path) -> set[tuple[int, int]]:
    train_slices_df = load_train_slices(project_root)
    return {
        (int(row.pseudo_userId), int(row.target_movieId))
        for row in train_slices_df.itertuples(index=False)
    }


def assign_label(
    future_rating: float | None,
    target_movie: int,
) -> int:
    if target_movie == 1:
        return 1
    if future_rating is None or pd.isna(future_rating):
        return 0
    return 1 if float(future_rating) >= 4.0 else 0


if __name__ == "__main__":
    main()
