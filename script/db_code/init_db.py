from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from script.service_code.movie_import_service import import_movie_dataframe


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
DEFAULT_BOOTSTRAP_NEW_RELEASES_PATH = (
    PROJECT_ROOT / "data" / "new" / "bootstrap_new_releases_30.csv"
)


CREATE_TABLE_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS users (
        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'cold_start',
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS user_genre_preferences (
        user_id INTEGER NOT NULL,
        genre TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (user_id, genre),
        FOREIGN KEY (user_id) REFERENCES users(user_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS movies (
        movie_id INTEGER PRIMARY KEY,
        title TEXT NOT NULL,
        year INTEGER,
        genres TEXT NOT NULL DEFAULT '[]',
        main_genre TEXT NOT NULL DEFAULT '',
        link TEXT,
        poster_url TEXT,
        source TEXT NOT NULL DEFAULT 'base',
        in_main_catalog INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS movie_stats (
        movie_id INTEGER PRIMARY KEY,
        avg_rating REAL NOT NULL DEFAULT 0.0,
        rating_count INTEGER NOT NULL DEFAULT 0,
        popularity_score REAL NOT NULL DEFAULT 0.0,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (movie_id) REFERENCES movies(movie_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS user_feedback (
        feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        movie_id INTEGER NOT NULL,
        feedback_type TEXT NOT NULL,
        inferred_rating REAL,
        comment TEXT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(user_id),
        FOREIGN KEY (movie_id) REFERENCES movies(movie_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS recommendation_log (
        recommendation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        movie_id INTEGER NOT NULL,
        pipeline_stage TEXT NOT NULL,
        source_split TEXT NOT NULL DEFAULT 'online',
        score REAL,
        rank_position INTEGER,
        is_cold_start INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(user_id),
        FOREIGN KEY (movie_id) REFERENCES movies(movie_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS new_release_bucket (
        bucket_id INTEGER PRIMARY KEY AUTOINCREMENT,
        movie_id INTEGER NOT NULL UNIQUE,
        bucket_week INTEGER NOT NULL,
        imported_week TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (movie_id) REFERENCES movies(movie_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS model_registry (
        registry_id INTEGER PRIMARY KEY AUTOINCREMENT,
        stage TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version TEXT NOT NULL,
        model_path TEXT NOT NULL,
        is_active INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,
]


CREATE_INDEX_STATEMENTS = [
    "CREATE INDEX IF NOT EXISTS idx_feedback_user_time ON user_feedback(user_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_feedback_movie ON user_feedback(movie_id)",
    "CREATE INDEX IF NOT EXISTS idx_recommendation_user_time ON recommendation_log(user_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_recommendation_stage ON recommendation_log(pipeline_stage)",
    "CREATE INDEX IF NOT EXISTS idx_new_release_bucket_week ON new_release_bucket(bucket_week)",
    "CREATE INDEX IF NOT EXISTS idx_model_registry_stage_active ON model_registry(stage, is_active)",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize SQLite database for MovieWeekly.")
    parser.add_argument(
        "--db-path",
        type=str,
        default=str(DEFAULT_DB_PATH),
        help="SQLite database file path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    db_path = Path(args.db_path)
    initialize_database(db_path)


def initialize_database(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    normalized_db_path = Path(db_path)
    normalized_db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(normalized_db_path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        for statement in CREATE_TABLE_STATEMENTS:
            connection.execute(statement)
        for statement in CREATE_INDEX_STATEMENTS:
            connection.execute(statement)
        connection.commit()

    bootstrap_new_release_buckets(normalized_db_path)
    print(f"database_initialized: {normalized_db_path}")
    return normalized_db_path


def bootstrap_new_release_buckets(
    db_path: str | Path = DEFAULT_DB_PATH,
    bootstrap_csv_path: str | Path = DEFAULT_BOOTSTRAP_NEW_RELEASES_PATH,
) -> None:
    normalized_db_path = Path(db_path)
    normalized_bootstrap_csv_path = Path(bootstrap_csv_path)
    if not normalized_bootstrap_csv_path.exists():
        return

    with sqlite3.connect(normalized_db_path) as connection:
        movie_count = connection.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
        bucket_count = connection.execute("SELECT COUNT(*) FROM new_release_bucket").fetchone()[0]

    if int(movie_count) > 0 or int(bucket_count) > 0:
        return

    bootstrap_df = pd.read_csv(normalized_bootstrap_csv_path)
    if bootstrap_df.empty:
        return

    bootstrap_df["genres"] = bootstrap_df["genres"].fillna("").astype(str).str.split("|")
    chunks = [
        bootstrap_df.iloc[0:10].copy(),
        bootstrap_df.iloc[10:20].copy(),
        bootstrap_df.iloc[20:30].copy(),
    ]
    imported_weeks = [
        "bootstrap-week-1",
        "bootstrap-week-2",
        "bootstrap-week-3",
    ]
    for chunk, bucket_week, imported_week in zip(chunks, [1, 2, 3], imported_weeks):
        if chunk.empty:
            continue
        import_movie_dataframe(
            movies_df=chunk,
            imported_week=imported_week,
            bucket_week=bucket_week,
            add_to_main_catalog=False,
            db_path=normalized_db_path,
        )


if __name__ == "__main__":
    main()
