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


def add_recommendation_records(
    user_id: int,
    recommendations: list[dict[str, object]],
    pipeline_stage: str,
    source_split: str = "online",
    is_cold_start: bool = False,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    if not recommendations:
        return 0

    normalized_pipeline_stage = normalize_text(pipeline_stage, field_name="pipeline_stage")
    normalized_source_split = normalize_text(source_split, field_name="source_split")

    rows_to_insert = []
    for recommendation in recommendations:
        rows_to_insert.append(
            (
                int(user_id),
                int(recommendation["movie_id"]),
                normalized_pipeline_stage,
                normalized_source_split,
                normalize_optional_float(recommendation.get("score")),
                normalize_optional_int(recommendation.get("rank_position")),
                1 if bool(is_cold_start) else 0,
            )
        )

    with get_connection(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO recommendation_log (
                user_id, movie_id, pipeline_stage, source_split,
                score, rank_position, is_cold_start
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        connection.commit()
    return len(rows_to_insert)


def clear_user_recommendations(
    user_id: int,
    pipeline_stage: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    query = "DELETE FROM recommendation_log WHERE user_id = ?"
    parameters: list[object] = [int(user_id)]

    if pipeline_stage is not None:
        query += " AND pipeline_stage = ?"
        parameters.append(normalize_text(pipeline_stage, field_name="pipeline_stage"))

    with get_connection(db_path) as connection:
        connection.execute(query, tuple(parameters))
        connection.commit()


def replace_user_recommendations(
    user_id: int,
    recommendations: list[dict[str, object]],
    pipeline_stage: str,
    source_split: str = "online",
    is_cold_start: bool = False,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    clear_user_recommendations(user_id=user_id, pipeline_stage=pipeline_stage, db_path=db_path)
    return add_recommendation_records(
        user_id=user_id,
        recommendations=recommendations,
        pipeline_stage=pipeline_stage,
        source_split=source_split,
        is_cold_start=is_cold_start,
        db_path=db_path,
    )


def list_user_recommendations(
    user_id: int,
    pipeline_stage: str | None = None,
    limit: int | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    query = """
        SELECT
            rl.recommendation_id,
            rl.user_id,
            rl.movie_id,
            rl.pipeline_stage,
            rl.source_split,
            rl.score,
            rl.rank_position,
            rl.is_cold_start,
            rl.created_at,
            m.title,
            m.year,
            m.genres,
            m.main_genre,
            m.link,
            m.poster_url
        FROM recommendation_log AS rl
        INNER JOIN movies AS m
            ON rl.movie_id = m.movie_id
        WHERE rl.user_id = ?
    """
    parameters: list[object] = [int(user_id)]

    if pipeline_stage is not None:
        query += " AND rl.pipeline_stage = ?"
        parameters.append(normalize_text(pipeline_stage, field_name="pipeline_stage"))

    query += " ORDER BY rl.created_at DESC, rl.rank_position ASC, rl.recommendation_id DESC"
    if limit is not None:
        query += " LIMIT ?"
        parameters.append(int(limit))

    with get_connection(db_path) as connection:
        rows = connection.execute(query, tuple(parameters)).fetchall()
    return [dict(row) for row in rows]


def list_latest_user_recommendations(
    user_id: int,
    pipeline_stage: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    normalized_pipeline_stage = normalize_text(pipeline_stage, field_name="pipeline_stage")
    with get_connection(db_path) as connection:
        latest_timestamp_row = connection.execute(
            """
            SELECT MAX(created_at) AS latest_created_at
            FROM recommendation_log
            WHERE user_id = ?
              AND pipeline_stage = ?
            """,
            (int(user_id), normalized_pipeline_stage),
        ).fetchone()

        if latest_timestamp_row is None or latest_timestamp_row["latest_created_at"] is None:
            return []

        rows = connection.execute(
            """
            SELECT
                rl.recommendation_id,
                rl.user_id,
                rl.movie_id,
                rl.pipeline_stage,
                rl.source_split,
                rl.score,
                rl.rank_position,
                rl.is_cold_start,
                rl.created_at,
                m.title,
                m.year,
                m.genres,
                m.main_genre,
                m.link,
                m.poster_url
            FROM recommendation_log AS rl
            INNER JOIN movies AS m
                ON rl.movie_id = m.movie_id
            WHERE rl.user_id = ?
              AND rl.pipeline_stage = ?
              AND rl.created_at = ?
            ORDER BY rl.rank_position ASC, rl.recommendation_id ASC
            """,
            (
                int(user_id),
                normalized_pipeline_stage,
                latest_timestamp_row["latest_created_at"],
            ),
        ).fetchall()
    return [dict(row) for row in rows]


def normalize_text(value: str, field_name: str) -> str:
    normalized_value = str(value).strip()
    if not normalized_value:
        raise ValueError(f"{field_name} cannot be empty.")
    return normalized_value


def normalize_optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def normalize_optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)
