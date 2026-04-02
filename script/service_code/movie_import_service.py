from __future__ import annotations

from pathlib import Path

import pandas as pd

from script.db_code.movie_repository import (
    import_movie_stats_from_dataframe,
    import_movies_from_dataframe,
    set_movie_main_catalog_flag,
    upsert_movie,
    upsert_movie_stats,
)
from script.db_code.new_release_repository import add_movie_to_new_release_bucket


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
DEFAULT_NEW_RELEASE_SOURCE = "new_release"


def import_single_movie(
    movie_id: int,
    title: str,
    year: int | None,
    genres: list[str],
    imported_week: str,
    link: str | None = None,
    poster_url: str | None = None,
    avg_rating: float = 0.0,
    rating_count: int = 0,
    popularity_score: float | None = None,
    bucket_week: int = 1,
    add_to_main_catalog: bool = False,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    normalized_popularity_score = (
        float(popularity_score) if popularity_score is not None else float(rating_count)
    )

    upsert_movie(
        movie_id=movie_id,
        title=title,
        year=year,
        genres=genres,
        link=link,
        poster_url=poster_url,
        source=DEFAULT_NEW_RELEASE_SOURCE,
        in_main_catalog=bool(add_to_main_catalog),
        db_path=db_path,
    )
    upsert_movie_stats(
        movie_id=movie_id,
        avg_rating=avg_rating,
        rating_count=rating_count,
        popularity_score=normalized_popularity_score,
        db_path=db_path,
    )
    add_movie_to_new_release_bucket(
        movie_id=movie_id,
        bucket_week=bucket_week,
        imported_week=imported_week,
        db_path=db_path,
    )
    return {
        "movie_id": int(movie_id),
        "imported_week": str(imported_week),
        "bucket_week": int(bucket_week),
        "source": DEFAULT_NEW_RELEASE_SOURCE,
        "in_main_catalog": bool(add_to_main_catalog),
    }


def import_movie_dataframe(
    movies_df: pd.DataFrame,
    imported_week: str,
    bucket_week: int = 1,
    add_to_main_catalog: bool = False,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    normalized_movies_df = normalize_movie_import_dataframe(movies_df)
    movie_columns_df = normalized_movies_df[
        ["movie_id", "title", "year", "genres", "link", "poster_url"]
    ].copy()
    stats_columns_df = normalized_movies_df[
        ["movie_id", "avg_rating", "rating_count", "popularity_score"]
    ].copy()

    imported_movie_count = import_movies_from_dataframe(
        movie_columns_df,
        source=DEFAULT_NEW_RELEASE_SOURCE,
        in_main_catalog=bool(add_to_main_catalog),
        db_path=db_path,
    )
    updated_stats_count = import_movie_stats_from_dataframe(
        stats_columns_df,
        db_path=db_path,
    )

    for movie_id in normalized_movies_df["movie_id"].astype(int).tolist():
        add_movie_to_new_release_bucket(
            movie_id=movie_id,
            bucket_week=bucket_week,
            imported_week=imported_week,
            db_path=db_path,
        )

    return {
        "imported_movie_count": int(imported_movie_count),
        "updated_stats_count": int(updated_stats_count),
        "bucket_week": int(bucket_week),
        "imported_week": str(imported_week),
        "source": DEFAULT_NEW_RELEASE_SOURCE,
    }


def move_movies_into_main_catalog(
    movie_ids: list[int],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    moved_count = 0
    for movie_id in movie_ids:
        set_movie_main_catalog_flag(
            movie_id=int(movie_id),
            in_main_catalog=True,
            db_path=db_path,
        )
        moved_count += 1
    return moved_count


def normalize_movie_import_dataframe(movies_df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"movie_id", "title", "year", "genres"}
    missing_columns = required_columns.difference(movies_df.columns)
    if missing_columns:
        raise ValueError(
            f"Movie import DataFrame missing columns: {sorted(missing_columns)}"
        )

    normalized_df = movies_df.copy()
    normalized_df["movie_id"] = normalized_df["movie_id"].astype(int)
    normalized_df["title"] = normalized_df["title"].astype(str).str.strip()
    normalized_df["year"] = pd.to_numeric(normalized_df["year"], errors="coerce").astype("Int64")

    if "link" not in normalized_df.columns:
        normalized_df["link"] = None
    if "poster_url" not in normalized_df.columns:
        normalized_df["poster_url"] = None
    if "avg_rating" not in normalized_df.columns:
        normalized_df["avg_rating"] = 0.0
    if "rating_count" not in normalized_df.columns:
        normalized_df["rating_count"] = 0
    if "popularity_score" not in normalized_df.columns:
        normalized_df["popularity_score"] = normalized_df["rating_count"]

    normalized_df["avg_rating"] = pd.to_numeric(
        normalized_df["avg_rating"], errors="coerce"
    ).fillna(0.0)
    normalized_df["rating_count"] = pd.to_numeric(
        normalized_df["rating_count"], errors="coerce"
    ).fillna(0).astype(int)
    normalized_df["popularity_score"] = pd.to_numeric(
        normalized_df["popularity_score"], errors="coerce"
    ).fillna(normalized_df["rating_count"])
    return normalized_df

