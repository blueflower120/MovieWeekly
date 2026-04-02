from __future__ import annotations

import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def add_movie_to_new_release_bucket(
    movie_id: int,
    bucket_week: int,
    imported_week: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    normalized_bucket_week = normalize_bucket_week(bucket_week)
    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO new_release_bucket (movie_id, bucket_week, imported_week)
            VALUES (?, ?, ?)
            ON CONFLICT(movie_id) DO UPDATE SET
                bucket_week = excluded.bucket_week,
                imported_week = excluded.imported_week
            """,
            (int(movie_id), normalized_bucket_week, str(imported_week)),
        )
        connection.commit()


def list_new_release_bucket(
    bucket_week: int | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    query = """
        SELECT
            nr.bucket_id,
            nr.movie_id,
            nr.bucket_week,
            nr.imported_week,
            nr.created_at,
            m.title,
            m.year,
            m.genres,
            m.main_genre,
            m.link,
            m.poster_url,
            ms.avg_rating,
            ms.rating_count,
            ms.popularity_score
        FROM new_release_bucket AS nr
        INNER JOIN movies AS m
            ON nr.movie_id = m.movie_id
        LEFT JOIN movie_stats AS ms
            ON nr.movie_id = ms.movie_id
        WHERE 1 = 1
    """
    parameters: list[object] = []

    if bucket_week is not None:
        query += " AND nr.bucket_week = ?"
        parameters.append(normalize_bucket_week(bucket_week))

    query += " ORDER BY nr.bucket_week ASC, nr.created_at DESC, nr.movie_id ASC"

    with get_connection(db_path) as connection:
        rows = connection.execute(query, tuple(parameters)).fetchall()
    return [dict(row) for row in rows]


def rotate_new_release_bucket(
    imported_week: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[int]:
    moved_to_main_catalog_movie_ids: list[int] = []
    with get_connection(db_path) as connection:
        old_rows = connection.execute(
            """
            SELECT movie_id
            FROM new_release_bucket
            WHERE bucket_week = 3
            ORDER BY movie_id ASC
            """
        ).fetchall()
        moved_to_main_catalog_movie_ids = [int(row["movie_id"]) for row in old_rows]

        connection.execute(
            "DELETE FROM new_release_bucket WHERE bucket_week = 3"
        )
        connection.execute(
            """
            UPDATE new_release_bucket
            SET bucket_week = bucket_week + 1
            WHERE bucket_week IN (1, 2)
            """
        )
        connection.commit()

    return moved_to_main_catalog_movie_ids


def clear_movie_from_bucket(
    movie_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    with get_connection(db_path) as connection:
        connection.execute(
            "DELETE FROM new_release_bucket WHERE movie_id = ?",
            (int(movie_id),),
        )
        connection.commit()


def list_bucket_movie_ids(
    bucket_week: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[int]:
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT movie_id
            FROM new_release_bucket
            WHERE bucket_week = ?
            ORDER BY movie_id ASC
            """,
            (normalize_bucket_week(bucket_week),),
        ).fetchall()
    return [int(row["movie_id"]) for row in rows]


def list_all_bucket_movie_ids(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[int]:
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT movie_id
            FROM new_release_bucket
            ORDER BY bucket_week ASC, movie_id ASC
            """
        ).fetchall()
    return [int(row["movie_id"]) for row in rows]


def normalize_bucket_week(bucket_week: int) -> int:
    normalized_bucket_week = int(bucket_week)
    if normalized_bucket_week not in {1, 2, 3}:
        raise ValueError(f"bucket_week must be one of 1, 2, 3. Got: {bucket_week}")
    return normalized_bucket_week
