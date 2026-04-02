from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from script.retrieval_code.retrievers.base import BaseRetriever


class UserCFRetriever(BaseRetriever):
    def __init__(
        self,
        min_rating: float = 4.0,
        max_sim_neighbors: int = 200,
        max_history_items: int = 100,
    ) -> None:
        super().__init__(name="usercf")
        self.min_rating = min_rating
        self.max_sim_neighbors = max_sim_neighbors
        self.max_history_items = max_history_items
        self.user_similarity_map: dict[int, list[tuple[int, float]]] = {}
        self.user_positive_history_map: dict[int, list[tuple[int, float]]] = {}

    def fit(self, train_df: pd.DataFrame, movie_features_df: pd.DataFrame) -> None:
        positive_df = train_df[train_df["rating"] >= self.min_rating].copy()
        positive_df = positive_df.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)

        item_to_users: dict[int, list[int]] = (
            positive_df.groupby("movieId")["userId"].apply(lambda values: values.astype(int).tolist()).to_dict()
        )

        user_count: dict[int, int] = defaultdict(int)
        co_count: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))

        self.user_positive_history_map = {}
        for user_id, user_history_df in positive_df.groupby("userId"):
            sorted_history = user_history_df.sort_values(["timestamp", "movieId"])
            self.user_positive_history_map[int(user_id)] = [
                (int(movie_id), float(rating))
                for movie_id, rating in sorted_history[["movieId", "rating"]].itertuples(
                    index=False, name=None
                )
            ]
            user_count[int(user_id)] = len(dict.fromkeys(sorted_history["movieId"].astype(int).tolist()))

        for user_ids in item_to_users.values():
            unique_user_ids = list(dict.fromkeys(user_ids))
            if len(unique_user_ids) < 2:
                continue

            item_weight = 1.0 / math.log(1.0 + len(unique_user_ids))
            for user_u in unique_user_ids:
                for user_v in unique_user_ids:
                    if user_u == user_v:
                        continue
                    co_count[user_u][user_v] += item_weight

        similarity_map: dict[int, list[tuple[int, float]]] = {}
        for user_u, related_users in co_count.items():
            neighbors: list[tuple[int, float]] = []
            for user_v, co_score in related_users.items():
                denominator = math.sqrt(user_count[user_u] * user_count[user_v])
                if denominator == 0:
                    continue
                similarity = co_score / denominator
                neighbors.append((int(user_v), similarity))

            neighbors.sort(key=lambda item: (-item[1], item[0]))
            similarity_map[int(user_u)] = neighbors[: self.max_sim_neighbors]

        self.user_similarity_map = similarity_map

    def retrieve(
        self,
        user_ids: list[int],
        history_df: pd.DataFrame,
        topk: int,
    ) -> pd.DataFrame:
        if not self.user_similarity_map:
            raise ValueError("UserCFRetriever must be fitted before retrieve().")

        user_history_map = self.build_user_history_map(history_df)
        positive_history_df = history_df[history_df["rating"] >= self.min_rating].copy()
        positive_history_df = positive_history_df.sort_values(
            ["userId", "timestamp", "movieId"]
        ).reset_index(drop=True)

        current_positive_history_map: dict[int, list[tuple[int, float]]] = {}
        for user_id, user_history_df in positive_history_df.groupby("userId"):
            current_positive_history_map[int(user_id)] = [
                (int(movie_id), float(rating))
                for movie_id, rating in user_history_df[["movieId", "rating"]].itertuples(
                    index=False, name=None
                )
            ]

        candidate_rows: list[dict[str, int | float]] = []

        for user_id in user_ids:
            user_id = int(user_id)
            current_history = current_positive_history_map.get(user_id, [])
            if not current_history:
                continue

            current_movie_ids = [movie_id for movie_id, _ in current_history]
            if len(current_movie_ids) > self.max_history_items:
                current_movie_ids = current_movie_ids[-self.max_history_items :]

            current_movie_id_set = set(current_movie_ids)
            seen_movie_ids = user_history_map.get(user_id, set())
            score_map: dict[int, float] = defaultdict(float)

            for neighbor_user_id, similarity in self.user_similarity_map.get(user_id, []):
                neighbor_history = self.user_positive_history_map.get(int(neighbor_user_id), [])
                if not neighbor_history:
                    continue

                for movie_id, rating in neighbor_history:
                    if movie_id in seen_movie_ids:
                        continue
                    if movie_id in current_movie_id_set:
                        continue
                    rating_weight = float(rating) / 5.0
                    score_map[int(movie_id)] += similarity * rating_weight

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
