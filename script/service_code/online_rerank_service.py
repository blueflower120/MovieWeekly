from __future__ import annotations

import ast
import json

import pandas as pd

from script.rerank_code.mmr import MMRConfig, rerank_user_candidates
from script.rerank_code.rerank_rules import RerankRuleConfig, build_user_similarity_lookup


def run_online_rerank(
    rank_ranked_df: pd.DataFrame,
    output_topk: int = 10,
    lambda_relevance: float = 0.85,
    keep_topn_stable: int = 3,
) -> pd.DataFrame:
    if rank_ranked_df.empty:
        return pd.DataFrame()

    candidate_df = rank_ranked_df.copy()
    similarity_df = build_online_similarity_df(candidate_df)

    mmr_config = MMRConfig(
        lambda_relevance=float(lambda_relevance),
        output_topk=int(output_topk),
        keep_topn_stable=int(keep_topn_stable),
    )
    rule_config = RerankRuleConfig(keep_topn_stable=int(keep_topn_stable))

    reranked_frames: list[pd.DataFrame] = []
    for user_id, user_candidate_df in candidate_df.groupby("userId", sort=False):
        similarity_lookup = build_user_similarity_lookup(similarity_df, int(user_id))
        reranked_user_df = rerank_user_candidates(
            user_candidate_df=user_candidate_df,
            similarity_lookup=similarity_lookup,
            mmr_config=mmr_config,
            rule_config=rule_config,
        )
        reranked_user_df["userId"] = int(user_id)
        reranked_frames.append(reranked_user_df)

    reranked_df = pd.concat(reranked_frames, ignore_index=True) if reranked_frames else pd.DataFrame()
    if reranked_df.empty:
        return reranked_df

    reranked_df = reranked_df.rename(
        columns={"rerank_rank": "final_rank", "pre_rerank_score": "final_score"}
    )
    reranked_df = reranked_df.sort_values(
        by=["userId", "final_rank", "movieId"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    return reranked_df


def build_online_similarity_df(candidate_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for user_id, user_candidate_df in candidate_df.groupby("userId", sort=False):
        user_rows = list(user_candidate_df.itertuples(index=False))
        for left_index in range(len(user_rows)):
            for right_index in range(left_index + 1, len(user_rows)):
                left_row = user_rows[left_index]
                right_row = user_rows[right_index]
                genre_similarity, year_similarity, similarity = compute_pair_similarity(
                    left_genres=parse_genre_list(getattr(left_row, "genre_list", "[]")),
                    right_genres=parse_genre_list(getattr(right_row, "genre_list", "[]")),
                    left_year=getattr(left_row, "year", None),
                    right_year=getattr(right_row, "year", None),
                )
                rows.append(
                    {
                        "userId": int(user_id),
                        "left_movieId": int(left_row.movieId),
                        "right_movieId": int(right_row.movieId),
                        "genre_similarity": float(genre_similarity),
                        "year_similarity": float(year_similarity),
                        "similarity": float(similarity),
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            "userId",
            "left_movieId",
            "right_movieId",
            "genre_similarity",
            "year_similarity",
            "similarity",
        ],
    )


def parse_genre_list(raw_value: object) -> list[str]:
    if raw_value is None:
        return []
    if isinstance(raw_value, list):
        return [str(item).strip() for item in raw_value if str(item).strip()]

    raw_text = str(raw_value).strip()
    if not raw_text:
        return []
    if raw_text.startswith("[") and raw_text.endswith("]"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(raw_text)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            except (ValueError, SyntaxError):
                return []
    if "|" in raw_text:
        return [part.strip() for part in raw_text.split("|") if part.strip()]
    return [raw_text]


def compute_pair_similarity(
    left_genres: list[str],
    right_genres: list[str],
    left_year: object,
    right_year: object,
) -> tuple[float, float, float]:
    left_genre_set = {genre for genre in left_genres if genre}
    right_genre_set = {genre for genre in right_genres if genre}
    genre_similarity = jaccard_similarity(left_genre_set, right_genre_set)
    year_similarity = compute_year_similarity(left_year, right_year)
    similarity = 0.8 * genre_similarity + 0.2 * year_similarity
    return float(genre_similarity), float(year_similarity), float(similarity)


def jaccard_similarity(left_genres: set[str], right_genres: set[str]) -> float:
    if not left_genres or not right_genres:
        return 0.0
    union = left_genres | right_genres
    if not union:
        return 0.0
    return len(left_genres & right_genres) / len(union)


def compute_year_similarity(left_year: object, right_year: object) -> float:
    if pd.isna(left_year) or pd.isna(right_year):
        return 0.0
    return 1.0 / (1.0 + abs(int(left_year) - int(right_year)) / 5.0)
