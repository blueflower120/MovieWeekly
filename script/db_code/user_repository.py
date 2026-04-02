from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
DEFAULT_REGISTRATION_INVITE_CODE = os.environ.get(
    "MOVIEWEEKLY_INVITE_CODE",
    "MovieWeekly2026",
)


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def hash_password(password: str) -> str:
    normalized_password = password.strip()
    if not normalized_password:
        raise ValueError("Password cannot be empty.")
    return hashlib.sha256(normalized_password.encode("utf-8")).hexdigest()


def get_user_by_username(
    username: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object] | None:
    normalized_username = normalize_username(username)
    with get_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT user_id, username, password_hash, status, created_at, updated_at
            FROM users
            WHERE username = ?
            """,
            (normalized_username,),
        ).fetchone()
    return dict(row) if row is not None else None


def create_user(
    username: str,
    password: str,
    status: str = "cold_start",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    normalized_username = normalize_username(username)
    password_hash = hash_password(password)

    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO users (username, password_hash, status)
            VALUES (?, ?, ?)
            """,
            (normalized_username, password_hash, status),
        )
        user_id = int(cursor.lastrowid)
        connection.commit()

    created_user = get_user_by_username(normalized_username, db_path)
    if created_user is None:
        raise RuntimeError(f"Failed to create user: {normalized_username}")
    return created_user


def register_user(
    username: str,
    password: str,
    invite_code: str,
    status: str = "cold_start",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    normalized_username = normalize_username(username)
    validate_invite_code(invite_code)

    existing_user = get_user_by_username(normalized_username, db_path)
    if existing_user is not None:
        raise ValueError("Username already exists.")

    return create_user(
        username=normalized_username,
        password=password,
        status=status,
        db_path=db_path,
    )


def authenticate_user(
    username: str,
    password: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    existing_user = get_user_by_username(username, db_path)
    if existing_user is None:
        raise ValueError("User does not exist.")

    if not verify_password(password=password, password_hash=str(existing_user["password_hash"])):
        raise ValueError("Invalid password.")

    return existing_user


def authenticate_or_create_user(
    username: str,
    password: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[dict[str, object], bool]:
    existing_user = get_user_by_username(username, db_path)
    if existing_user is None:
        created_user = create_user(username=username, password=password, db_path=db_path)
        return created_user, True

    if not verify_password(password=password, password_hash=str(existing_user["password_hash"])):
        raise ValueError("Invalid password.")

    return existing_user, False


def verify_password(password: str, password_hash: str) -> bool:
    return hash_password(password) == str(password_hash)


def update_user_status(
    user_id: int,
    status: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    with get_connection(db_path) as connection:
        connection.execute(
            """
            UPDATE users
            SET status = ?, updated_at = CURRENT_TIMESTAMP
            WHERE user_id = ?
            """,
            (status, int(user_id)),
        )
        connection.commit()


def save_user_genre_preferences(
    user_id: int,
    genres: list[str],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    normalized_genres = sorted({normalize_genre(genre) for genre in genres if normalize_genre(genre)})
    with get_connection(db_path) as connection:
        connection.execute(
            "DELETE FROM user_genre_preferences WHERE user_id = ?",
            (int(user_id),),
        )
        if normalized_genres:
            connection.executemany(
                """
                INSERT INTO user_genre_preferences (user_id, genre)
                VALUES (?, ?)
                """,
                [(int(user_id), genre) for genre in normalized_genres],
            )
        connection.commit()


def get_user_genre_preferences(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[str]:
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT genre
            FROM user_genre_preferences
            WHERE user_id = ?
            ORDER BY genre ASC
            """,
            (int(user_id),),
        ).fetchall()
    return [str(row["genre"]) for row in rows]


def get_user_status(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str | None:
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT status FROM users WHERE user_id = ?",
            (int(user_id),),
        ).fetchone()
    return None if row is None else str(row["status"])


def normalize_username(username: str) -> str:
    normalized_username = username.strip()
    if not normalized_username:
        raise ValueError("Username cannot be empty.")
    if len(normalized_username) < 3:
        raise ValueError("Username must contain at least 3 characters.")
    if len(normalized_username) > 32:
        raise ValueError("Username cannot exceed 32 characters.")
    if re.fullmatch(r"[A-Za-z0-9_]+", normalized_username) is None:
        raise ValueError("Username can only contain letters, numbers, and underscores.")
    return normalized_username


def normalize_genre(genre: str) -> str:
    return str(genre).strip()


def validate_invite_code(invite_code: str) -> None:
    normalized_invite_code = str(invite_code).strip()
    if not normalized_invite_code:
        raise ValueError("Invite code cannot be empty.")
    if normalized_invite_code != DEFAULT_REGISTRATION_INVITE_CODE:
        raise ValueError("Invalid invite code.")


def get_registration_invite_code_hint() -> str:
    return DEFAULT_REGISTRATION_INVITE_CODE
