from __future__ import annotations

import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
VALID_FEEDBACK_TYPES = {"rate", "save", "not_interested", "click"}


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def add_feedback(
    user_id: int,
    movie_id: int,
    feedback_type: str,
    inferred_rating: float | None = None,
    comment: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    normalized_feedback_type = normalize_feedback_type(feedback_type)
    normalized_rating = normalize_inferred_rating(normalized_feedback_type, inferred_rating)
    normalized_comment = normalize_optional_text(comment)

    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO user_feedback (
                user_id, movie_id, feedback_type, inferred_rating, comment
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                int(user_id),
                int(movie_id),
                normalized_feedback_type,
                normalized_rating,
                normalized_comment,
            ),
        )
        feedback_id = int(cursor.lastrowid)
        connection.commit()
    return feedback_id


def list_user_feedback(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
    feedback_type: str | None = None,
    limit: int | None = None,
) -> list[dict[str, object]]:
    query = """
        SELECT
            feedback_id,
            user_id,
            movie_id,
            feedback_type,
            inferred_rating,
            comment,
            created_at
        FROM user_feedback
        WHERE user_id = ?
    """
    parameters: list[object] = [int(user_id)]

    if feedback_type is not None:
        query += " AND feedback_type = ?"
        parameters.append(normalize_feedback_type(feedback_type))

    query += " ORDER BY created_at DESC, feedback_id DESC"
    if limit is not None:
        query += " LIMIT ?"
        parameters.append(int(limit))

    with get_connection(db_path) as connection:
        rows = connection.execute(query, tuple(parameters)).fetchall()
    return [dict(row) for row in rows]


def count_effective_feedback(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    with get_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT COUNT(*) AS feedback_count
            FROM user_feedback
            WHERE user_id = ?
              AND feedback_type IN ('rate', 'save', 'not_interested')
            """,
            (int(user_id),),
        ).fetchone()
    return 0 if row is None else int(row["feedback_count"])


def count_feedback_by_type(
    user_id: int,
    feedback_type: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    normalized_feedback_type = normalize_feedback_type(feedback_type)
    with get_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT COUNT(*) AS feedback_count
            FROM user_feedback
            WHERE user_id = ?
              AND feedback_type = ?
            """,
            (int(user_id), normalized_feedback_type),
        ).fetchone()
    return 0 if row is None else int(row["feedback_count"])


def list_user_rated_movies(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT
                feedback_id,
                user_id,
                movie_id,
                inferred_rating,
                created_at
            FROM user_feedback
            WHERE user_id = ?
              AND feedback_type = 'rate'
            ORDER BY created_at DESC, feedback_id DESC
            """,
            (int(user_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def list_user_saved_movies(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT
                feedback_id,
                user_id,
                movie_id,
                inferred_rating,
                created_at
            FROM user_feedback
            WHERE user_id = ?
              AND feedback_type = 'save'
            ORDER BY created_at DESC, feedback_id DESC
            """,
            (int(user_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def list_user_not_interested_movies(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT
                feedback_id,
                user_id,
                movie_id,
                inferred_rating,
                created_at
            FROM user_feedback
            WHERE user_id = ?
              AND feedback_type = 'not_interested'
            ORDER BY created_at DESC, feedback_id DESC
            """,
            (int(user_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def normalize_feedback_type(feedback_type: str) -> str:
    normalized_feedback_type = str(feedback_type).strip().lower()
    if normalized_feedback_type not in VALID_FEEDBACK_TYPES:
        raise ValueError(f"Unsupported feedback_type: {feedback_type}")
    return normalized_feedback_type


def normalize_inferred_rating(
    feedback_type: str,
    inferred_rating: float | None,
) -> float | None:
    if feedback_type == "save":
        return 4.0
    if feedback_type == "not_interested":
        return 0.0
    if feedback_type == "click":
        return None
    if inferred_rating is None:
        raise ValueError("Explicit rating feedback requires inferred_rating.")
    return float(inferred_rating)


def normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    normalized_value = str(value).strip()
    return normalized_value or None
