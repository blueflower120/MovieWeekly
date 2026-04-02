from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


RESULT_COLUMNS = ["userId", "movieId", "score", "rank", "source"]


class BaseRetriever(ABC):
    name: str

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, movie_features_df: pd.DataFrame) -> None:
        """Build retriever state from training interactions and movie metadata."""

    @abstractmethod
    def retrieve(
        self,
        user_ids: list[int],
        history_df: pd.DataFrame,
        topk: int,
    ) -> pd.DataFrame:
        """Return candidates with columns defined by RESULT_COLUMNS."""

    def empty_result(self) -> pd.DataFrame:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    def finalize_candidates(self, candidates_df: pd.DataFrame, topk: int) -> pd.DataFrame:
        if candidates_df.empty:
            return self.empty_result()

        required_columns = {"userId", "movieId", "score"}
        missing_columns = required_columns.difference(candidates_df.columns)
        if missing_columns:
            raise ValueError(
                f"{self.name} candidates missing required columns: {sorted(missing_columns)}"
            )

        result_df = candidates_df.loc[:, ["userId", "movieId", "score"]].copy()
        result_df["userId"] = result_df["userId"].astype(int)
        result_df["movieId"] = result_df["movieId"].astype(int)
        result_df["score"] = result_df["score"].astype(float)
        result_df = result_df.sort_values(
            ["userId", "score", "movieId"], ascending=[True, False, True]
        )
        result_df = result_df.groupby("userId", group_keys=False).head(topk).copy()
        result_df["rank"] = result_df.groupby("userId").cumcount() + 1
        result_df["source"] = self.name
        return result_df.loc[:, RESULT_COLUMNS].reset_index(drop=True)

    @staticmethod
    def build_user_history_map(history_df: pd.DataFrame) -> dict[int, set[int]]:
        grouped = history_df.groupby("userId")["movieId"]
        return {
            int(user_id): set(movie_ids.astype(int).tolist())
            for user_id, movie_ids in grouped
        }

    @staticmethod
    def filter_seen_movies(
        candidates_df: pd.DataFrame,
        user_history_map: dict[int, set[int]],
    ) -> pd.DataFrame:
        if candidates_df.empty:
            return candidates_df.copy()

        mask = [
            int(movie_id) not in user_history_map.get(int(user_id), set())
            for user_id, movie_id in zip(candidates_df["userId"], candidates_df["movieId"])
        ]
        return candidates_df.loc[mask].copy()
