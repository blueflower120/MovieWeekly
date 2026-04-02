from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.prerank_code.feature_builder import build_training_feature_table


DEFAULT_RANDOM_SEED = 20260401
DEFAULT_NEGATIVE_SAMPLE_SIZE = 50
DEFAULT_LOW_RATING_THRESHOLD = 2.5
DEFAULT_POSITIVE_RATING_THRESHOLD = 4.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build prerank training samples.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root directory.",
    )
    parser.add_argument(
        "--negative-sample-size",
        type=int,
        default=DEFAULT_NEGATIVE_SAMPLE_SIZE,
        help="Number of layered random negatives to sample for each slice.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed for negative sampling.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data") / "prerank_data" / "train_samples.csv",
        help="Output CSV path for built prerank training samples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_path = (
        args.output_path
        if args.output_path.is_absolute()
        else (project_root / args.output_path).resolve()
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_samples_df = build_training_sample_table(
        project_root=project_root,
        negative_sample_size=args.negative_sample_size,
        random_seed=args.random_seed,
    )
    train_samples_df.to_csv(output_path, index=False)

    positive_count = int(train_samples_df["label"].sum()) if not train_samples_df.empty else 0
    negative_count = int((train_samples_df["label"] == 0).sum()) if not train_samples_df.empty else 0
    print(f"train_samples: {len(train_samples_df)} rows")
    print(f"positive_samples: {positive_count}")
    print(f"negative_samples: {negative_count}")
    print(f"output_path: {output_path}")


def build_training_sample_table(
    project_root: str | Path | None = None,
    negative_sample_size: int = DEFAULT_NEGATIVE_SAMPLE_SIZE,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    prerank_dir = root / "data" / "prerank_data"

    train_slices_df = pd.read_csv(prerank_dir / "train_slices.csv")
    train_future_labels_df = pd.read_csv(prerank_dir / "train_future_labels.csv")
    training_feature_df = build_training_feature_table(project_root=root)

    return build_sample_table(
        feature_df=training_feature_df,
        train_slices_df=train_slices_df,
        train_future_labels_df=train_future_labels_df,
        negative_sample_size=negative_sample_size,
        random_seed=random_seed,
    )


def build_sample_table(
    feature_df: pd.DataFrame,
    train_slices_df: pd.DataFrame,
    train_future_labels_df: pd.DataFrame,
    negative_sample_size: int,
    random_seed: int,
) -> pd.DataFrame:
    target_movie_map = (
        train_slices_df.set_index("pseudo_userId")["target_movieId"].astype(int).to_dict()
    )
    future_feedback_map = build_future_feedback_map(train_future_labels_df)

    sampled_frames: list[pd.DataFrame] = []
    for pseudo_user_id, user_feature_df in feature_df.groupby("userId", sort=False):
        pseudo_user_id = int(pseudo_user_id)
        target_movie_id = target_movie_map.get(pseudo_user_id)
        if target_movie_id is None:
            continue

        future_feedback = future_feedback_map.get(
            pseudo_user_id,
            {"future_positive_movie_ids": set(), "future_five_star_movie_ids": set(), "future_low_movie_ids": set()},
        )
        positive_movie_ids = set(future_feedback["future_positive_movie_ids"])
        positive_movie_ids.add(int(target_movie_id))
        five_star_movie_ids = set(future_feedback["future_five_star_movie_ids"])
        five_star_movie_ids.add(int(target_movie_id))
        low_movie_ids = set(future_feedback["future_low_movie_ids"])

        positive_df = user_feature_df[user_feature_df["movieId"].isin(positive_movie_ids)].copy()
        if positive_df.empty:
            continue

        positive_df["label"] = 1
        positive_df["sample_weight"] = positive_df["movieId"].map(
            lambda movie_id: 2.0 if int(movie_id) in five_star_movie_ids else 1.2
        )
        positive_df["target_movie"] = (
            positive_df["movieId"].astype(int) == int(target_movie_id)
        ).astype(int)
        positive_df["future_positive"] = 1
        positive_df["future_low"] = 0

        negative_pool_df = user_feature_df[
            ~user_feature_df["movieId"].isin(positive_movie_ids)
        ].copy()
        if negative_pool_df.empty:
            sampled_frames.append(positive_df)
            continue

        low_negative_df = negative_pool_df[
            negative_pool_df["movieId"].isin(low_movie_ids)
        ].copy()
        low_negative_df["label"] = 0
        low_negative_df["sample_weight"] = 1.0
        low_negative_df["target_movie"] = 0
        low_negative_df["future_positive"] = 0
        low_negative_df["future_low"] = 1

        remaining_negative_df = negative_pool_df.drop(index=low_negative_df.index, errors="ignore")
        layered_negative_df = layered_sample_negatives(
            negative_pool_df=remaining_negative_df,
            sample_size=negative_sample_size,
            random_state=random_seed + pseudo_user_id,
        )
        if not layered_negative_df.empty:
            layered_negative_df = layered_negative_df.copy()
            layered_negative_df["label"] = 0
            layered_negative_df["sample_weight"] = 1.0
            layered_negative_df["target_movie"] = 0
            layered_negative_df["future_positive"] = 0
            layered_negative_df["future_low"] = 0

        sampled_df = pd.concat(
            [positive_df, low_negative_df, layered_negative_df],
            ignore_index=False,
        ).drop_duplicates(["userId", "movieId"])
        sampled_frames.append(sampled_df)

    if not sampled_frames:
        return pd.DataFrame()

    train_samples_df = pd.concat(sampled_frames, ignore_index=True)
    train_samples_df["userId"] = train_samples_df["userId"].astype(int)
    train_samples_df["movieId"] = train_samples_df["movieId"].astype(int)
    train_samples_df["label"] = train_samples_df["label"].astype(int)
    train_samples_df["sample_weight"] = train_samples_df["sample_weight"].astype(float)
    train_samples_df["target_movie"] = train_samples_df["target_movie"].astype(int)
    train_samples_df["future_positive"] = train_samples_df["future_positive"].astype(int)
    train_samples_df["future_low"] = train_samples_df["future_low"].astype(int)
    return train_samples_df.sort_values(["userId", "label", "movieId"], ascending=[True, False, True]).reset_index(drop=True)


def build_future_feedback_map(
    train_future_labels_df: pd.DataFrame,
) -> dict[int, dict[str, set[int]]]:
    future_feedback_map: dict[int, dict[str, set[int]]] = {}

    for pseudo_user_id, future_df in train_future_labels_df.groupby("pseudo_userId", sort=False):
        pseudo_user_id = int(pseudo_user_id)
        future_positive_movie_ids = set(
            future_df[future_df["rating"] >= DEFAULT_POSITIVE_RATING_THRESHOLD]["movieId"]
            .astype(int)
            .tolist()
        )
        future_five_star_movie_ids = set(
            future_df[future_df["rating"] >= 5.0]["movieId"].astype(int).tolist()
        )
        future_low_movie_ids = set(
            future_df[future_df["rating"] <= DEFAULT_LOW_RATING_THRESHOLD]["movieId"]
            .astype(int)
            .tolist()
        )
        future_feedback_map[pseudo_user_id] = {
            "future_positive_movie_ids": future_positive_movie_ids,
            "future_five_star_movie_ids": future_five_star_movie_ids,
            "future_low_movie_ids": future_low_movie_ids,
        }

    return future_feedback_map


def layered_sample_negatives(
    negative_pool_df: pd.DataFrame,
    sample_size: int,
    random_state: int,
) -> pd.DataFrame:
    if negative_pool_df.empty or sample_size <= 0:
        return negative_pool_df.iloc[0:0].copy()

    bucket_configs = [
        (1, 100, 10),
        (101, 300, 15),
        (301, 800, 15),
        (801, 1500, 10),
    ]

    sampled_frames: list[pd.DataFrame] = []
    used_indices: set[int] = set()

    for lower_rank, upper_rank, default_take in bucket_configs:
        bucket_df = negative_pool_df[
            (negative_pool_df["best_rank"] >= lower_rank)
            & (negative_pool_df["best_rank"] <= upper_rank)
        ]
        if bucket_df.empty:
            continue

        remaining_quota = sample_size - len(used_indices)
        if remaining_quota <= 0:
            break

        take_count = min(default_take, len(bucket_df), remaining_quota)
        if take_count <= 0:
            continue

        sampled_bucket_df = bucket_df.sample(n=take_count, random_state=random_state)
        sampled_frames.append(sampled_bucket_df)
        used_indices.update(sampled_bucket_df.index.tolist())

    sampled_df = (
        pd.concat(sampled_frames, ignore_index=False)
        if sampled_frames
        else negative_pool_df.iloc[0:0].copy()
    )
    if len(sampled_df) < sample_size:
        remaining_df = negative_pool_df.drop(index=list(used_indices), errors="ignore")
        if not remaining_df.empty:
            extra_df = remaining_df.sample(
                n=min(sample_size - len(sampled_df), len(remaining_df)),
                random_state=random_state,
            )
            sampled_df = pd.concat([sampled_df, extra_df], ignore_index=False)

    return sampled_df.head(sample_size).copy()


if __name__ == "__main__":
    main()
