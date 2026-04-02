from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from script.retrieval_code.retrievers.base import BaseRetriever


class ItemCFRetriever(BaseRetriever):
    def __init__(
        self,
        min_rating: float = 4.0,
        max_sim_neighbors: int = 200,
        max_history_items: int = 100,
    ) -> None:
        super().__init__(name="itemcf")
        self.min_rating = min_rating
        self.max_sim_neighbors = max_sim_neighbors
        self.max_history_items = max_history_items
        self.item_similarity_map: dict[int, list[tuple[int, float]]] = {}

    def fit(self, train_df: pd.DataFrame, movie_features_df: pd.DataFrame) -> None:
        positive_df = train_df[train_df["rating"] >= self.min_rating].copy()
        positive_df = positive_df.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)

        item_count: dict[int, int] = defaultdict(int)
        co_count: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

        user_positive_items = (
            positive_df.groupby("userId")["movieId"].apply(lambda values: values.astype(int).tolist())
        )

        for movie_ids in user_positive_items:
            unique_movie_ids = list(dict.fromkeys(movie_ids))
            if len(unique_movie_ids) < 2:
                for movie_id in unique_movie_ids:
                    item_count[movie_id] += 1
                continue

            user_weight = 1.0 / math.log(1.0 + len(unique_movie_ids))
            for movie_i in unique_movie_ids:
                item_count[movie_i] += 1
                for movie_j in unique_movie_ids:
                    if movie_i == movie_j:
                        continue
                    co_count[movie_i][movie_j] += user_weight

        similarity_map: dict[int, list[tuple[int, float]]] = {}
        for movie_i, related_movies in co_count.items():
            neighbors: list[tuple[int, float]] = []
            for movie_j, co_score in related_movies.items():
                denominator = math.sqrt(item_count[movie_i] * item_count[movie_j])
                if denominator == 0:
                    continue
                similarity = co_score / denominator
                neighbors.append((movie_j, similarity))

            neighbors.sort(key=lambda item: (-item[1], item[0]))
            similarity_map[movie_i] = neighbors[: self.max_sim_neighbors]

        self.item_similarity_map = similarity_map

    def retrieve(
        self,
        user_ids: list[int],
        history_df: pd.DataFrame,
        topk: int,
    ) -> pd.DataFrame:
        if not self.item_similarity_map:
            raise ValueError("ItemCFRetriever must be fitted before retrieve().")

        user_history_map = self.build_user_history_map(history_df)
        positive_history_df = history_df[history_df["rating"] >= self.min_rating].copy()
        positive_history_df = positive_history_df.sort_values(
            ["userId", "timestamp", "movieId"]
        ).reset_index(drop=True)

        candidate_rows: list[dict[str, int | float]] = []

        for user_id in user_ids:
            user_id = int(user_id)
            seen_movie_ids = user_history_map.get(user_id, set())
            user_history = positive_history_df[positive_history_df["userId"] == user_id]

            if user_history.empty:
                continue

            if len(user_history) > self.max_history_items:
                user_history = user_history.tail(self.max_history_items).copy()

            score_map: dict[int, float] = defaultdict(float)
            for movie_id, rating in user_history[["movieId", "rating"]].itertuples(index=False, name=None):
                movie_id = int(movie_id)
                rating_weight = float(rating) / 5.0
                for neighbor_movie_id, similarity in self.item_similarity_map.get(movie_id, []):
                    if neighbor_movie_id in seen_movie_ids:
                        continue
                    score_map[int(neighbor_movie_id)] += similarity * rating_weight

            for movie_id, score in score_map.items():
                candidate_rows.append(
                    {
                        "userId": user_id,
                        "movieId": int(movie_id),
                        "score": float(score),
                    }
                )

        candidates_df = pd.DataFrame(candidate_rows, columns=["userId", "movieId", "score"])
        return self.finalize_candidates(candidates_df, topk)
