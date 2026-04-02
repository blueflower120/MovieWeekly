from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import pandas as pd


@dataclass
class RerankRuleConfig:
    keep_topn_stable: int = 3
    max_main_genre_in_top10: int = 4
    duplicate_genre_penalty: float = 0.03
    high_similarity_penalty: float = 0.05
    low_popularity_penalty: float = 0.02
    popularity_threshold: float = 10.0
    high_similarity_threshold: float = 0.75


def apply_rule_adjustment(
    candidate_row: pd.Series,
    selected_rows: list[pd.Series],
    similarity_lookup: dict[tuple[int, int], float],
    config: RerankRuleConfig,
    current_position: int,
) -> float:
    if current_position <= config.keep_topn_stable:
        return 0.0

    penalty = 0.0
    main_genre = str(candidate_row.get("main_genre", "") or "")
    if main_genre:
        selected_genre_counter = Counter(
            str(selected_row.get("main_genre", "") or "")
            for selected_row in selected_rows
        )
        if selected_genre_counter[main_genre] >= config.max_main_genre_in_top10:
            penalty += config.duplicate_genre_penalty

    max_similarity = max_similarity_to_selected(
        candidate_movie_id=int(candidate_row["movieId"]),
        selected_rows=selected_rows,
        similarity_lookup=similarity_lookup,
    )
    if max_similarity >= config.high_similarity_threshold:
        penalty += config.high_similarity_penalty

    rating_count = candidate_row.get("rating_count", None)
    if rating_count is not None and not pd.isna(rating_count):
        if float(rating_count) < config.popularity_threshold:
            penalty += config.low_popularity_penalty

    return -penalty


def max_similarity_to_selected(
    candidate_movie_id: int,
    selected_rows: list[pd.Series],
    similarity_lookup: dict[tuple[int, int], float],
) -> float:
    if not selected_rows:
        return 0.0

    similarity_values = [
        similarity_lookup.get((candidate_movie_id, int(selected_row["movieId"])), 0.0)
        for selected_row in selected_rows
    ]
    return max(similarity_values) if similarity_values else 0.0


def build_user_similarity_lookup(
    similarity_df: pd.DataFrame,
    user_id: int,
) -> dict[tuple[int, int], float]:
    user_similarity_df = similarity_df[similarity_df["userId"] == int(user_id)].copy()
    lookup: dict[tuple[int, int], float] = {}
    for row in user_similarity_df.itertuples(index=False):
        left_key = (int(row.left_movieId), int(row.right_movieId))
        right_key = (int(row.right_movieId), int(row.left_movieId))
        lookup[left_key] = float(row.similarity)
        lookup[right_key] = float(row.similarity)
    return lookup
