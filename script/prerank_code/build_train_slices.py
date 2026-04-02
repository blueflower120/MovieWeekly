from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


POSITIVE_RATING = 5.0
DEFAULT_OFFSETS = [5, 4, 3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build prerank training slices from historical ratings."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root directory.",
    )
    parser.add_argument(
        "--min-history",
        type=int,
        default=5,
        help="Minimum number of interactions required before a slice target.",
    )
    parser.add_argument(
        "--offsets",
        type=int,
        nargs="+",
        default=DEFAULT_OFFSETS,
        help="Positive target offsets counted from the end of each user's 5-star list.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "prerank_data",
        help="Directory for generated prerank slice files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else (project_root / args.output_dir).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    ratings_df = load_ratings_df(project_root)
    kept_user_ids = load_kept_user_ids(project_root)

    train_slices_df, train_history_df, train_future_labels_df = build_train_slice_tables(
        ratings_df=ratings_df,
        kept_user_ids=kept_user_ids,
        offsets=sorted(set(args.offsets), reverse=True),
        min_history=args.min_history,
    )

    save_output_files(
        train_slices_df=train_slices_df,
        train_history_df=train_history_df,
        train_future_labels_df=train_future_labels_df,
        output_dir=output_dir,
    )

    print(f"train_slices: {len(train_slices_df)} rows")
    print(f"train_history: {len(train_history_df)} rows")
    print(f"train_future_labels: {len(train_future_labels_df)} rows")
    print(f"output_dir: {output_dir}")


def load_ratings_df(project_root: Path) -> pd.DataFrame:
    ratings_path = project_root / "data" / "raw" / "ratings.csv"
    ratings_df = pd.read_csv(ratings_path)
    return ratings_df.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)


def load_kept_user_ids(project_root: Path) -> set[int]:
    dataset_dir = project_root / "data" / "processed" / "dataset"
    valid_df = pd.read_csv(dataset_dir / "valid.csv")
    test_df = pd.read_csv(dataset_dir / "test.csv")
    return set(valid_df["userId"].astype(int)).intersection(test_df["userId"].astype(int))


def build_train_slice_tables(
    ratings_df: pd.DataFrame,
    kept_user_ids: set[int],
    offsets: list[int],
    min_history: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    positive_df = ratings_df[ratings_df["rating"] == POSITIVE_RATING].copy()

    slice_rows: list[dict[str, int | float]] = []
    history_frames: list[pd.DataFrame] = []
    future_label_frames: list[pd.DataFrame] = []
    slice_id = 1

    for user_id, user_positive_df in positive_df.groupby("userId", sort=False):
        user_id = int(user_id)
        if user_id not in kept_user_ids:
            continue

        full_user_history_df = ratings_df[ratings_df["userId"] == user_id].copy()
        positive_count = len(user_positive_df)
        if positive_count < min(offsets):
            continue

        for offset in offsets:
            if positive_count < offset:
                continue

            target_row = user_positive_df.iloc[-offset]
            target_timestamp = int(target_row["timestamp"])
            target_movie_id = int(target_row["movieId"])
            history_df = full_user_history_df[
                full_user_history_df["timestamp"] < target_timestamp
            ].copy()
            if len(history_df) <= min_history:
                continue

            current_slice_id = int(slice_id)
            pseudo_user_id = int(slice_id)
            slice_id += 1

            slice_rows.append(
                {
                    "slice_id": current_slice_id,
                    "pseudo_userId": pseudo_user_id,
                    "raw_userId": user_id,
                    "offset": int(offset),
                    "target_movieId": target_movie_id,
                    "target_rating": float(target_row["rating"]),
                    "target_timestamp": target_timestamp,
                    "history_len": int(len(history_df)),
                }
            )

            slice_history_df = history_df.copy()
            slice_history_df["slice_id"] = current_slice_id
            slice_history_df["pseudo_userId"] = pseudo_user_id
            slice_history_df["raw_userId"] = user_id
            history_frames.append(slice_history_df)

            future_df = full_user_history_df[
                full_user_history_df["timestamp"] > target_timestamp
            ].copy()
            if not future_df.empty:
                future_df["slice_id"] = current_slice_id
                future_df["pseudo_userId"] = pseudo_user_id
                future_df["raw_userId"] = user_id
                future_label_frames.append(future_df)

    train_slices_df = pd.DataFrame(slice_rows).sort_values(
        ["raw_userId", "target_timestamp", "offset", "slice_id"]
    ).reset_index(drop=True)

    if history_frames:
        train_history_df = pd.concat(history_frames, ignore_index=True)
        train_history_df = train_history_df.loc[
            :,
            [
                "slice_id",
                "pseudo_userId",
                "raw_userId",
                "movieId",
                "rating",
                "timestamp",
            ],
        ].sort_values(["pseudo_userId", "timestamp", "movieId"]).reset_index(drop=True)
    else:
        train_history_df = pd.DataFrame(
            columns=["slice_id", "pseudo_userId", "raw_userId", "movieId", "rating", "timestamp"]
        )

    if future_label_frames:
        train_future_labels_df = pd.concat(future_label_frames, ignore_index=True)
        train_future_labels_df = train_future_labels_df.loc[
            :,
            [
                "slice_id",
                "pseudo_userId",
                "raw_userId",
                "movieId",
                "rating",
                "timestamp",
            ],
        ].sort_values(["pseudo_userId", "timestamp", "movieId"]).reset_index(drop=True)
    else:
        train_future_labels_df = pd.DataFrame(
            columns=["slice_id", "pseudo_userId", "raw_userId", "movieId", "rating", "timestamp"]
        )

    return train_slices_df, train_history_df, train_future_labels_df


def save_output_files(
    train_slices_df: pd.DataFrame,
    train_history_df: pd.DataFrame,
    train_future_labels_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    train_slices_df.to_csv(output_dir / "train_slices.csv", index=False)
    train_history_df.to_csv(output_dir / "train_history.csv", index=False)
    train_future_labels_df.to_csv(output_dir / "train_future_labels.csv", index=False)


if __name__ == "__main__":
    main()
