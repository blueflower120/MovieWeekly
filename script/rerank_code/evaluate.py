from __future__ import annotations

from itertools import combinations
from typing import Iterable

import pandas as pd

from script.rank_code.evaluate import evaluate_candidates as evaluate_relevance_candidates


def evaluate_rerank(
    candidates_df: pd.DataFrame,
    target_df: pd.DataFrame,
    topk_list: Iterable[int],
) -> pd.DataFrame:
    relevance_df = evaluate_relevance_candidates(
        candidates_df=candidates_df,
        target_df=target_df,
        topk_list=topk_list,
    )
    diversity_metrics = [
        evaluate_diversity_at_topk(candidates_df, topk)
        for topk in sorted({int(topk) for topk in topk_list})
    ]
    diversity_df = pd.DataFrame(diversity_metrics)
    return relevance_df.merge(diversity_df, on="topk", how="left")


def evaluate_diversity_at_topk(
    candidates_df: pd.DataFrame,
    topk: int,
) -> dict[str, float | int]:
    topk_df = candidates_df[candidates_df["rank"] <= int(topk)].copy()
    if topk_df.empty:
        return {
            "topk": int(topk),
            "genre_coverage": 0.0,
            "main_genre_repeat_rate": 0.0,
            "avg_pairwise_genre_similarity": 0.0,
            "ild": 0.0,
        }

    per_user_metrics = []
    for _, user_df in topk_df.groupby("userId", sort=False):
        per_user_metrics.append(compute_user_diversity_metrics(user_df))

    metrics_df = pd.DataFrame(per_user_metrics)
    return {
        "topk": int(topk),
        "genre_coverage": float(metrics_df["genre_coverage"].mean()),
        "main_genre_repeat_rate": float(metrics_df["main_genre_repeat_rate"].mean()),
        "avg_pairwise_genre_similarity": float(metrics_df["avg_pairwise_genre_similarity"].mean()),
        "ild": float(metrics_df["ild"].mean()),
    }


def compute_user_diversity_metrics(user_df: pd.DataFrame) -> dict[str, float]:
    genre_sets = [parse_genre_set(value) for value in user_df["genre_list"].tolist()]
    main_genres = [str(value or "") for value in user_df["main_genre"].tolist()]

    unique_genres = set()
    for genre_set in genre_sets:
        unique_genres.update(genre_set)
    genre_coverage = float(len(unique_genres))

    total_items = len(main_genres)
    unique_main_genres = len({genre for genre in main_genres if genre})
    main_genre_repeat_rate = (
        1.0 - unique_main_genres / total_items if total_items > 0 else 0.0
    )

    pairwise_similarities = []
    for left_genres, right_genres in combinations(genre_sets, 2):
        pairwise_similarities.append(jaccard_similarity(left_genres, right_genres))

    avg_pairwise_genre_similarity = (
        float(sum(pairwise_similarities) / len(pairwise_similarities))
        if pairwise_similarities
        else 0.0
    )
    ild = 1.0 - avg_pairwise_genre_similarity

    return {
        "genre_coverage": genre_coverage,
        "main_genre_repeat_rate": main_genre_repeat_rate,
        "avg_pairwise_genre_similarity": avg_pairwise_genre_similarity,
        "ild": ild,
    }


def parse_genre_set(raw_genre_list: object) -> set[str]:
    if raw_genre_list is None or pd.isna(raw_genre_list):
        return set()
    if isinstance(raw_genre_list, list):
        return {str(item) for item in raw_genre_list if str(item)}
    if isinstance(raw_genre_list, str):
        normalized = raw_genre_list.strip()
        if normalized.startswith("[") and normalized.endswith("]"):
            try:
                import ast

                parsed = ast.literal_eval(normalized)
                if isinstance(parsed, list):
                    return {str(item) for item in parsed if str(item)}
            except (ValueError, SyntaxError):
                return set()
    return set()


def jaccard_similarity(left_genres: set[str], right_genres: set[str]) -> float:
    if not left_genres or not right_genres:
        return 0.0
    union = left_genres | right_genres
    if not union:
        return 0.0
    return len(left_genres & right_genres) / len(union)


def print_metrics(metrics_df: pd.DataFrame, title: str | None = None) -> None:
    if title:
        print(title)
    if metrics_df.empty:
        print("No metrics to display.")
        return

    display_df = metrics_df.copy()
    formatted_columns = [
        "hitrate",
        "ndcg",
        "genre_coverage",
        "main_genre_repeat_rate",
        "avg_pairwise_genre_similarity",
        "ild",
    ]
    for column in formatted_columns:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(lambda value: f"{value:.4f}")
    print(display_df.to_string(index=False))
