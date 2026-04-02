from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


SUPPORTED_SPLITS = {"valid", "test"}


@dataclass(frozen=True)
class RetrievalDataset:
    train_df: pd.DataFrame
    valid_df: pd.DataFrame
    test_df: pd.DataFrame
    test_history_df: pd.DataFrame
    train_movie_features_df: pd.DataFrame
    test_history_movie_features_df: pd.DataFrame

    def get_target_df(self, split: str) -> pd.DataFrame:
        split = validate_split(split)
        if split == "valid":
            return self.valid_df.copy()
        return self.test_df.copy()

    def get_history_df(self, split: str) -> pd.DataFrame:
        split = validate_split(split)
        if split == "valid":
            return self.train_df.copy()
        return self.test_history_df.copy()

    def get_movie_features_df(self, split: str) -> pd.DataFrame:
        split = validate_split(split)
        if split == "valid":
            return self.train_movie_features_df.copy()
        return self.test_history_movie_features_df.copy()

    def get_user_ids(self, split: str) -> list[int]:
        target_df = self.get_target_df(split)
        return target_df["userId"].drop_duplicates().astype(int).tolist()

    def get_candidate_movie_ids(self, split: str) -> list[int]:
        movie_features_df = self.get_movie_features_df(split)
        return movie_features_df["movie_id"].drop_duplicates().astype(int).tolist()


def validate_split(split: str) -> str:
    normalized_split = split.strip().lower()
    if normalized_split not in SUPPORTED_SPLITS:
        raise ValueError(
            f"Unsupported split: {split}. Expected one of {sorted(SUPPORTED_SPLITS)}."
        )
    return normalized_split


def _read_csv(csv_path: Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def load_retrieval_dataset(project_root: str | Path | None = None) -> RetrievalDataset:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]

    dataset_dir = root / "data" / "processed" / "dataset"
    movie_features_dir = root / "data" / "processed" / "movie_features"

    train_df = _sort_interactions(_read_csv(dataset_dir / "train.csv"))
    valid_df = _sort_targets(_read_csv(dataset_dir / "valid.csv"))
    test_df = _sort_targets(_read_csv(dataset_dir / "test.csv"))
    test_history_df = _sort_interactions(_read_csv(dataset_dir / "test_history.csv"))

    train_movie_features_df = _sort_movie_features(
        _read_csv(movie_features_dir / "train_movie_features.csv")
    )
    test_history_movie_features_df = _sort_movie_features(
        _read_csv(movie_features_dir / "test_history_movie_features.csv")
    )

    return RetrievalDataset(
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        test_history_df=test_history_df,
        train_movie_features_df=train_movie_features_df,
        test_history_movie_features_df=test_history_movie_features_df,
    )


def _sort_interactions(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)


def _sort_targets(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)


def _sort_movie_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["movie_id"]).reset_index(drop=True)
