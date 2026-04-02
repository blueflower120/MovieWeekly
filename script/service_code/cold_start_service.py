from __future__ import annotations

from pathlib import Path

import pandas as pd

from script.cold_start_code.build_cold_start_pool import build_cold_start_pool
from script.cold_start_code.cold_start_ranker import rank_cold_start_candidates
from script.cold_start_code.cold_start_rerank import rerank_cold_start_candidates
from script.db_code.movie_repository import (
    import_movie_stats_from_dataframe,
    import_movies_from_dataframe,
)
from script.db_code.recommendation_repository import replace_user_recommendations
from script.db_code.user_repository import get_user_genre_preferences, save_user_genre_preferences


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
COLD_START_DATA_DIR = PROJECT_ROOT / "data" / "cold_start_data"
POOL_PATH = COLD_START_DATA_DIR / "cold_start_candidate_pool.csv"
RANKED_CANDIDATES_PATH = COLD_START_DATA_DIR / "cold_start_ranked_candidates.csv"
TOP10_PATH = COLD_START_DATA_DIR / "cold_start_top10.csv"

DEFAULT_RANK_TOPK = 50
DEFAULT_RERANK_INPUT_TOPK = 30
DEFAULT_OUTPUT_TOPK = 10
DEFAULT_PIPELINE_STAGE = "cold_start_rerank"
DEFAULT_COLD_START_MOVIE_SOURCE = "cold_start_pool"


def ensure_cold_start_pool_ready() -> Path:
    pool_path = Path(POOL_PATH)
    if pool_path.exists():
        return pool_path

    pool_df, _ = build_cold_start_pool()
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    pool_df.to_csv(pool_path, index=False, encoding="utf-8-sig")
    return pool_path


def save_user_onboarding_preferences(
    user_id: int,
    selected_genres: list[str],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[str]:
    normalized_genres = normalize_selected_genres(selected_genres)
    if len(normalized_genres) < 1:
        raise ValueError("selected_genres cannot be empty.")

    save_user_genre_preferences(
        user_id=user_id,
        genres=normalized_genres,
        db_path=db_path,
    )
    return normalized_genres


def get_cold_start_recommendations(
    user_id: int,
    selected_genres: list[str] | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    persist_result: bool = True,
) -> list[dict[str, object]]:
    genres = (
        normalize_selected_genres(selected_genres)
        if selected_genres is not None
        else get_user_genre_preferences(user_id=user_id, db_path=db_path)
    )
    if not genres:
        raise ValueError("No cold-start genres found for this user.")

    ensure_cold_start_pool_ready()

    ranked_df = rank_cold_start_candidates(
        selected_genres=genres,
        topk=DEFAULT_RANK_TOPK,
        pool_path=POOL_PATH,
    )
    ranked_df.to_csv(RANKED_CANDIDATES_PATH, index=False, encoding="utf-8-sig")

    reranked_df = rerank_cold_start_candidates(
        input_path=RANKED_CANDIDATES_PATH,
        input_topk=DEFAULT_RERANK_INPUT_TOPK,
        output_topk=DEFAULT_OUTPUT_TOPK,
    )
    reranked_df.to_csv(TOP10_PATH, index=False, encoding="utf-8-sig")

    recommendation_records = dataframe_to_recommendation_records(reranked_df)
    if persist_result:
        ensure_recommendation_movies_exist(
            result_df=reranked_df,
            db_path=db_path,
        )
        replace_user_recommendations(
            user_id=user_id,
            recommendations=recommendation_records,
            pipeline_stage=DEFAULT_PIPELINE_STAGE,
            source_split="online",
            is_cold_start=True,
            db_path=db_path,
        )

    return recommendation_records


def onboard_and_recommend(
    user_id: int,
    selected_genres: list[str],
    db_path: str | Path = DEFAULT_DB_PATH,
    persist_result: bool = True,
) -> list[dict[str, object]]:
    save_user_onboarding_preferences(
        user_id=user_id,
        selected_genres=selected_genres,
        db_path=db_path,
    )
    return get_cold_start_recommendations(
        user_id=user_id,
        selected_genres=selected_genres,
        db_path=db_path,
        persist_result=persist_result,
    )


def dataframe_to_recommendation_records(result_df: pd.DataFrame) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in result_df.itertuples(index=False):
        records.append(
            {
                "movie_id": int(row.movie_id),
                "score": float(getattr(row, "rerank_score", getattr(row, "cold_start_score", 0.0))),
                "rank_position": int(
                    getattr(row, "rerank_rank", getattr(row, "cold_start_rank", len(records) + 1))
                ),
                "title": str(getattr(row, "title", "")),
                "year": None if pd.isna(getattr(row, "year", None)) else int(getattr(row, "year")),
                "genres": getattr(row, "genres", "[]"),
                "main_genre": str(getattr(row, "main_genre", "")),
                "link": getattr(row, "link", None),
                "source": str(getattr(row, "source", "base")),
                "avg_rating": float(getattr(row, "avg_rating", 0.0)),
                "rating_count": int(getattr(row, "rating_count", 0)),
            }
        )
    return records


def normalize_selected_genres(selected_genres: list[str]) -> list[str]:
    normalized: list[str] = []
    seen = set()
    for genre in selected_genres:
        normalized_genre = str(genre).strip()
        if not normalized_genre:
            continue
        lower_genre = normalized_genre.lower()
        if lower_genre in seen:
            continue
        seen.add(lower_genre)
        normalized.append(normalized_genre)
    return normalized


def ensure_recommendation_movies_exist(
    result_df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    if result_df.empty:
        return

    movie_columns_df = pd.DataFrame(
        {
            "movie_id": result_df["movie_id"].astype(int),
            "title": result_df["title"].astype(str),
            "year": pd.to_numeric(result_df["year"], errors="coerce").astype("Int64"),
            "genres": result_df["genres"].astype(str),
            "link": result_df.get("link"),
            "poster_url": None,
        }
    ).drop_duplicates(subset=["movie_id"])

    stats_columns_df = pd.DataFrame(
        {
            "movie_id": result_df["movie_id"].astype(int),
            "avg_rating": pd.to_numeric(result_df.get("avg_rating", 0.0), errors="coerce").fillna(0.0),
            "rating_count": pd.to_numeric(result_df.get("rating_count", 0), errors="coerce").fillna(0).astype(int),
            "popularity_score": pd.to_numeric(result_df.get("rating_count", 0), errors="coerce").fillna(0),
        }
    ).drop_duplicates(subset=["movie_id"])

    import_movies_from_dataframe(
        movie_columns_df,
        source=DEFAULT_COLD_START_MOVIE_SOURCE,
        in_main_catalog=True,
        db_path=db_path,
    )
    import_movie_stats_from_dataframe(
        stats_columns_df,
        db_path=db_path,
    )
