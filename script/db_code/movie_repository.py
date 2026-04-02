from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def get_movie_by_id(
    movie_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object] | None:
    with get_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT
                m.movie_id,
                m.title,
                m.year,
                m.genres,
                m.main_genre,
                m.link,
                m.poster_url,
                m.source,
                m.in_main_catalog,
                ms.avg_rating,
                ms.rating_count,
                ms.popularity_score
            FROM movies AS m
            LEFT JOIN movie_stats AS ms
                ON m.movie_id = ms.movie_id
            WHERE m.movie_id = ?
            """,
            (int(movie_id),),
        ).fetchone()
    return dict(row) if row is not None else None


def list_movies(
    db_path: str | Path = DEFAULT_DB_PATH,
    in_main_catalog: bool | None = None,
    source: str | None = None,
    limit: int | None = None,
) -> list[dict[str, object]]:
    query = """
        SELECT
            m.movie_id,
            m.title,
            m.year,
            m.genres,
            m.main_genre,
            m.link,
            m.poster_url,
            m.source,
            m.in_main_catalog,
            ms.avg_rating,
            ms.rating_count,
            ms.popularity_score
        FROM movies AS m
        LEFT JOIN movie_stats AS ms
            ON m.movie_id = ms.movie_id
        WHERE 1 = 1
    """
    parameters: list[object] = []

    if in_main_catalog is not None:
        query += " AND m.in_main_catalog = ?"
        parameters.append(1 if in_main_catalog else 0)
    if source is not None:
        query += " AND m.source = ?"
        parameters.append(str(source))

    query += " ORDER BY ms.popularity_score DESC, ms.rating_count DESC, m.movie_id ASC"
    if limit is not None:
        query += " LIMIT ?"
        parameters.append(int(limit))

    with get_connection(db_path) as connection:
        rows = connection.execute(query, tuple(parameters)).fetchall()
    return [dict(row) for row in rows]


def upsert_movie(
    movie_id: int,
    title: str,
    year: int | None,
    genres: list[str],
    link: str | None = None,
    poster_url: str | None = None,
    source: str = "base",
    in_main_catalog: bool = True,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    normalized_genres = normalize_genres(genres)
    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO movies (
                movie_id, title, year, genres, main_genre, link, poster_url, source, in_main_catalog
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(movie_id) DO UPDATE SET
                title = excluded.title,
                year = excluded.year,
                genres = excluded.genres,
                main_genre = excluded.main_genre,
                link = excluded.link,
                poster_url = excluded.poster_url,
                source = excluded.source,
                in_main_catalog = excluded.in_main_catalog,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                int(movie_id),
                normalize_title(title),
                normalize_year(year),
                json.dumps(normalized_genres, ensure_ascii=False),
                normalized_genres[0] if normalized_genres else "",
                normalize_optional_text(link),
                normalize_optional_text(poster_url),
                str(source),
                1 if in_main_catalog else 0,
            ),
        )
        connection.commit()


def upsert_movie_stats(
    movie_id: int,
    avg_rating: float = 0.0,
    rating_count: int = 0,
    popularity_score: float = 0.0,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO movie_stats (
                movie_id, avg_rating, rating_count, popularity_score
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(movie_id) DO UPDATE SET
                avg_rating = excluded.avg_rating,
                rating_count = excluded.rating_count,
                popularity_score = excluded.popularity_score,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                int(movie_id),
                float(avg_rating),
                int(rating_count),
                float(popularity_score),
            ),
        )
        connection.commit()


def set_movie_main_catalog_flag(
    movie_id: int,
    in_main_catalog: bool,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    with get_connection(db_path) as connection:
        connection.execute(
            """
            UPDATE movies
            SET in_main_catalog = ?, updated_at = CURRENT_TIMESTAMP
            WHERE movie_id = ?
            """,
            (1 if in_main_catalog else 0, int(movie_id)),
        )
        connection.commit()


def import_movies_from_dataframe(
    movies_df: pd.DataFrame,
    source: str = "base",
    in_main_catalog: bool = True,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    required_columns = {"movie_id", "title", "year", "genres"}
    missing_columns = required_columns.difference(movies_df.columns)
    if missing_columns:
        raise ValueError(f"Movies DataFrame missing columns: {sorted(missing_columns)}")

    imported_count = 0
    for row in movies_df.itertuples(index=False):
        upsert_movie(
            movie_id=int(row.movie_id),
            title=str(row.title),
            year=None if pd.isna(row.year) else int(row.year),
            genres=parse_genres_value(row.genres),
            link=getattr(row, "link", None),
            poster_url=getattr(row, "poster_url", None),
            source=source,
            in_main_catalog=in_main_catalog,
            db_path=db_path,
        )
        imported_count += 1
    return imported_count


def import_movie_stats_from_dataframe(
    stats_df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    required_columns = {"movie_id", "avg_rating", "rating_count"}
    missing_columns = required_columns.difference(stats_df.columns)
    if missing_columns:
        raise ValueError(f"Stats DataFrame missing columns: {sorted(missing_columns)}")

    updated_count = 0
    for row in stats_df.itertuples(index=False):
        popularity_score = (
            float(getattr(row, "popularity_score"))
            if hasattr(row, "popularity_score") and not pd.isna(getattr(row, "popularity_score"))
            else float(getattr(row, "rating_count"))
        )
        upsert_movie_stats(
            movie_id=int(row.movie_id),
            avg_rating=float(row.avg_rating),
            rating_count=int(row.rating_count),
            popularity_score=popularity_score,
            db_path=db_path,
        )
        updated_count += 1
    return updated_count


def parse_genres_value(raw_value: object) -> list[str]:
    if isinstance(raw_value, list):
        return normalize_genres(raw_value)
    if raw_value is None or pd.isna(raw_value):
        return []
    if isinstance(raw_value, str):
        stripped_value = raw_value.strip()
        if stripped_value.startswith("[") and stripped_value.endswith("]"):
            try:
                parsed = json.loads(stripped_value)
                if isinstance(parsed, list):
                    return normalize_genres(parsed)
            except json.JSONDecodeError:
                pass
        if "|" in stripped_value:
            return normalize_genres(stripped_value.split("|"))
        return normalize_genres([stripped_value])
    return []


def normalize_genres(genres: list[str]) -> list[str]:
    return [genre.strip() for genre in genres if str(genre).strip()]


def normalize_title(title: str) -> str:
    normalized_title = str(title).strip()
    if not normalized_title:
        raise ValueError("Movie title cannot be empty.")
    return normalized_title


def normalize_year(year: int | None) -> int | None:
    if year is None or pd.isna(year):
        return None
    return int(year)


def normalize_optional_text(value: str | None) -> str | None:
    if value is None or pd.isna(value):
        return None
    normalized_value = str(value).strip()
    return normalized_value or None
