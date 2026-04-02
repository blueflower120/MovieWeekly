from __future__ import annotations

import ast
from collections import Counter, defaultdict

import pandas as pd

from script.retrieval_code.retrievers.base import BaseRetriever


class RuleBasedRetriever(BaseRetriever):
    def __init__(
        self,
        min_rating: float = 4.0,
        max_history_items: int = 100,
        genre_weight: float = 1.0,
        year_weight: float = 0.2,
    ) -> None:
        super().__init__(name="rule_based")
        self.min_rating = min_rating
        self.max_history_items = max_history_items
        self.genre_weight = genre_weight
        self.year_weight = year_weight
        self.movie_profile_map: dict[int, dict[str, object]] = {}

    def fit(self, train_df: pd.DataFrame, movie_features_df: pd.DataFrame) -> None:
        movie_profile_map: dict[int, dict[str, object]] = {}
        for row in movie_features_df.itertuples(index=False):
            movie_profile_map[int(row.movie_id)] = {
                "genres": _parse_genre_list(row.genre_list),
                "year": _safe_year(row.year),
            }

        self.movie_profile_map = movie_profile_map

    def retrieve(
        self,
        user_ids: list[int],
        history_df: pd.DataFrame,
        topk: int,
    ) -> pd.DataFrame:
        if not self.movie_profile_map:
            raise ValueError("RuleBasedRetriever must be fitted before retrieve().")

        user_history_map = self.build_user_history_map(history_df)
        positive_history_df = history_df[history_df["rating"] >= self.min_rating].copy()
        positive_history_df = positive_history_df.sort_values(
            ["userId", "timestamp", "movieId"]
        ).reset_index(drop=True)

        user_positive_history_map: dict[int, list[tuple[int, float]]] = {}
        for user_id, user_history_df in positive_history_df.groupby("userId"):
            trimmed_history_df = user_history_df.tail(self.max_history_items)
            user_positive_history_map[int(user_id)] = [
                (int(movie_id), float(rating))
                for movie_id, rating in trimmed_history_df[["movieId", "rating"]].itertuples(
                    index=False, name=None
                )
            ]

        candidate_rows: list[dict[str, int | float]] = []
        all_movie_ids = list(self.movie_profile_map.keys())

        for user_id in user_ids:
            user_id = int(user_id)
            positive_history = user_positive_history_map.get(user_id, [])
            if not positive_history:
                continue

            seen_movie_ids = user_history_map.get(user_id, set())
            preferred_genres, mean_year = self._build_user_preference(positive_history)

            score_map: dict[int, float] = {}
            for movie_id in all_movie_ids:
                if movie_id in seen_movie_ids:
                    continue

                movie_profile = self.movie_profile_map[movie_id]
                genre_score = self._genre_score(
                    preferred_genres=preferred_genres,
                    movie_genres=movie_profile["genres"],
                )
                if genre_score <= 0:
                    continue

                year_score = _year_similarity(mean_year, movie_profile["year"])
                score_map[movie_id] = (
                    self.genre_weight * genre_score
                    + self.year_weight * year_score
                )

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

    def _build_user_preference(
        self,
        positive_history: list[tuple[int, float]],
    ) -> tuple[dict[str, float], int | None]:
        genre_counter: dict[str, float] = defaultdict(float)
        years: list[int] = []

        for movie_id, rating in positive_history:
            movie_profile = self.movie_profile_map.get(int(movie_id))
            if movie_profile is None:
                continue

            rating_weight = float(rating) / 5.0
            genres = movie_profile["genres"]
            if genres:
                per_genre_weight = rating_weight / len(genres)
                for genre in genres:
                    genre_counter[str(genre)] += per_genre_weight

            year = movie_profile["year"]
            if year is not None:
                years.append(int(year))

        mean_year = int(round(sum(years) / len(years))) if years else None
        top_genres = dict(Counter(genre_counter).most_common(5))
        return top_genres, mean_year

    @staticmethod
    def _genre_score(preferred_genres: dict[str, float], movie_genres: set[str]) -> float:
        if not preferred_genres or not movie_genres:
            return 0.0

        matched_weight = sum(preferred_genres.get(genre, 0.0) for genre in movie_genres)
        total_weight = sum(preferred_genres.values())
        if total_weight == 0:
            return 0.0
        return matched_weight / total_weight


def _parse_genre_list(raw_genre_list: object) -> set[str]:
    if pd.isna(raw_genre_list):
        return set()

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


def _year_similarity(target_year: int | None, candidate_year: int | None) -> float:
    if target_year is None or candidate_year is None:
        return 0.0
    year_gap = abs(target_year - candidate_year)
    return 1.0 / (1.0 + year_gap / 5.0)

