from __future__ import annotations

import pandas as pd

from script.retrieval_code.retrievers.base import BaseRetriever


class PopularRetriever(BaseRetriever):
    def __init__(self) -> None:
        super().__init__(name="popular")
        self.popular_movies_df = pd.DataFrame(columns=["movieId", "score"])

    def fit(self, train_df: pd.DataFrame, movie_features_df: pd.DataFrame) -> None:
        movie_stats_df = movie_features_df.loc[:, ["movie_id", "rating_count", "avg_rating"]].copy()
        movie_stats_df = movie_stats_df.rename(columns={"movie_id": "movieId"})
        movie_stats_df["rating_count"] = movie_stats_df["rating_count"].fillna(0).astype(int)
        movie_stats_df["avg_rating"] = movie_stats_df["avg_rating"].fillna(0.0).astype(float)

        movie_stats_df = movie_stats_df.sort_values(
            ["rating_count", "avg_rating", "movieId"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
        movie_stats_df["score"] = movie_stats_df["rating_count"].astype(float)
        self.popular_movies_df = movie_stats_df.loc[:, ["movieId", "score"]].copy()

    def retrieve(
        self,
        user_ids: list[int],
        history_df: pd.DataFrame,
        topk: int,
    ) -> pd.DataFrame:
        if self.popular_movies_df.empty:
            raise ValueError("PopularRetriever must be fitted before retrieve().")

        user_history_map = self.build_user_history_map(history_df)
        candidate_rows: list[dict[str, int | float]] = []

        for user_id in user_ids:
            seen_movie_ids = user_history_map.get(int(user_id), set())
            kept_count = 0

            for movie_id, score in self.popular_movies_df.itertuples(index=False, name=None):
                if int(movie_id) in seen_movie_ids:
                    continue

                candidate_rows.append(
                    {
                        "userId": int(user_id),
                        "movieId": int(movie_id),
                        "score": float(score),
                    }
                )
                kept_count += 1
                if kept_count >= topk:
                    break

        candidates_df = pd.DataFrame(candidate_rows, columns=["userId", "movieId", "score"])
        return self.finalize_candidates(candidates_df, topk)
