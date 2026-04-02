from __future__ import annotations

import ast
from collections import defaultdict

import pandas as pd

from script.retrieval_code.retrievers.base import BaseRetriever


class ContentRetriever(BaseRetriever):
    def __init__(
        self,
        min_rating: float = 4.0,
        max_sim_neighbors: int = 200,
        max_history_items: int = 100,
        genre_weight: float = 0.8,
        year_weight: float = 0.2,
    ) -> None:
        super().__init__(name="content")
        self.min_rating = min_rating
        self.max_sim_neighbors = max_sim_neighbors
        self.max_history_items = max_history_items
        self.genre_weight = genre_weight
        self.year_weight = year_weight
        self.movie_profile_map: dict[int, dict[str, object]] = {}
        self.similar_movie_map: dict[int, list[tuple[int, float]]] = {}

    def fit(self, train_df: pd.DataFrame, movie_features_df: pd.DataFrame) -> None:
        profile_map: dict[int, dict[str, object]] = {}
        genre_to_movies: dict[str, set[int]] = defaultdict(set)

        for row in movie_features_df.itertuples(index=False):
            movie_id = int(row.movie_id)
            genres = _parse_genre_list(row.genre_list)
            year = _safe_year(row.year)
            popularity_score = float(row.rating_count) if pd.notna(row.rating_count) else 0.0

            profile_map[movie_id] = {
                "genres": genres,
                "year": year,
                "popularity_score": popularity_score,
            }
            for genre in genres:
                genre_to_movies[genre].add(movie_id)

        similar_movie_map: dict[int, list[tuple[int, float]]] = {}
        for movie_id, profile in profile_map.items():
            candidate_movie_ids: set[int] = set()
            for genre in profile["genres"]:
                candidate_movie_ids.update(genre_to_movies[genre])

            candidate_movie_ids.discard(movie_id)
            neighbors: list[tuple[int, float]] = []
            for candidate_movie_id in candidate_movie_ids:
                similarity = self._compute_similarity(profile, profile_map[candidate_movie_id])
                if similarity <= 0:
                    continue
                neighbors.append((candidate_movie_id, similarity))

            neighbors.sort(key=lambda item: (-item[1], item[0]))
            similar_movie_map[movie_id] = neighbors[: self.max_sim_neighbors]

        self.movie_profile_map = profile_map
        self.similar_movie_map = similar_movie_map

    def retrieve(
        self,
        user_ids: list[int],
        history_df: pd.DataFrame,
        topk: int,
    ) -> pd.DataFrame:
        if not self.similar_movie_map:
            raise ValueError("ContentRetriever must be fitted before retrieve().")

        user_history_map = self.build_user_history_map(history_df)
        positive_history_df = history_df[history_df["rating"] >= self.min_rating].copy()
        positive_history_df = positive_history_df.sort_values(
            ["userId", "timestamp", "movieId"]
        ).reset_index(drop=True)

        candidate_rows: list[dict[str, int | float]] = []

        for user_id in user_ids:
            user_id = int(user_id)
            user_history = positive_history_df[positive_history_df["userId"] == user_id]
            if user_history.empty:
                continue

            if len(user_history) > self.max_history_items:
                user_history = user_history.tail(self.max_history_items).copy()

            seen_movie_ids = user_history_map.get(user_id, set())
            score_map: dict[int, float] = defaultdict(float)

            for movie_id, rating in user_history[["movieId", "rating"]].itertuples(index=False, name=None):
                rating_weight = float(rating) / 5.0
                for neighbor_movie_id, similarity in self.similar_movie_map.get(int(movie_id), []):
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

    def _compute_similarity(
        self,
        left_profile: dict[str, object],
        right_profile: dict[str, object],
    ) -> float:
        left_genres = left_profile["genres"]
        right_genres = right_profile["genres"]
        genre_similarity = _jaccard_similarity(left_genres, right_genres)

        left_year = left_profile["year"]
        right_year = right_profile["year"]
        year_similarity = _year_similarity(left_year, right_year)

        popularity_bonus = _popularity_bonus(
            float(left_profile["popularity_score"]),
            float(right_profile["popularity_score"]),
        )

        return (
            self.genre_weight * genre_similarity
            + self.year_weight * year_similarity
            + popularity_bonus
        )


def _parse_genre_list(raw_genre_list: object) -> set[str]:
    if pd.isna(raw_genre_list):
        return set()

    if isinstance(raw_genre_list, list):
        return {str(genre) for genre in raw_genre_list if str(genre)}

    try:
        parsed = ast.literal_eval(str(raw_genre_list))
    except (ValueError, SyntaxError):
        return set()

    if not isinstance(parsed, list):
        return set()
    return {str(genre) for genre in parsed if str(genre)}


def _safe_year(raw_year: object) -> int | None:
    if pd.isna(raw_year):
        return None
    return int(raw_year)


def _jaccard_similarity(left_genres: set[str], right_genres: set[str]) -> float:
    if not left_genres or not right_genres:
        return 0.0
    union_size = len(left_genres | right_genres)
    if union_size == 0:
        return 0.0
    return len(left_genres & right_genres) / union_size


def _year_similarity(left_year: int | None, right_year: int | None) -> float:
    if left_year is None or right_year is None:
        return 0.0
    year_gap = abs(left_year - right_year)
    return 1.0 / (1.0 + year_gap / 5.0)


def _popularity_bonus(left_popularity: float, right_popularity: float) -> float:
    if left_popularity <= 0 or right_popularity <= 0:
        return 0.0
    return min(left_popularity, right_popularity) / max(left_popularity, right_popularity) * 0.05
