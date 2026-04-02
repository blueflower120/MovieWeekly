from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from script.cold_start_code.build_cold_start_pool import build_cold_start_pool
from script.scheduler_code.refresh_new_release_bucket import (
    refresh_new_release_bucket,
    summarize_bucket_state,
)
from script.service_code.movie_import_service import import_movie_dataframe


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
SERVICE_DATA_DIR = PROJECT_ROOT / "data" / "service_data"
NEW_DATA_DIR = PROJECT_ROOT / "data" / "new"
WEEKLY_UPDATE_LOG_PATH = SERVICE_DATA_DIR / "weekly_update_log.json"
DEFAULT_REMAINING_NEW_MOVIE_POOL_PATH = NEW_DATA_DIR / "remaining_new_movie_pool.csv"
WEEKLY_NEW_MOVIE_COUNT = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run weekly update for MovieWeekly.")
    parser.add_argument(
        "--imported-week",
        type=str,
        required=True,
        help="Current imported week label, e.g. 2026-W14.",
    )
    parser.add_argument(
        "--new-movie-path",
        type=str,
        default=None,
        help="Optional CSV path of this week's new movies.",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=str(DEFAULT_DB_PATH),
        help="SQLite database path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_weekly_update(
        imported_week=args.imported_week,
        new_movie_path=args.new_movie_path,
        db_path=args.db_path,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def run_weekly_update(
    imported_week: str,
    new_movie_path: str | Path | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    SERVICE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    import_summary: dict[str, object] = {
        "imported_movie_count": 0,
        "updated_stats_count": 0,
        "bucket_week": 1,
        "imported_week": str(imported_week),
        "source": "none",
    }

    bucket_refresh_summary = refresh_new_release_bucket(
        imported_week=imported_week,
        db_path=db_path,
    )

    auto_import_path = (
        Path(new_movie_path)
        if new_movie_path is not None
        else DEFAULT_REMAINING_NEW_MOVIE_POOL_PATH
    )
    auto_import_df = load_weekly_new_movies(
        new_movie_path=auto_import_path,
        weekly_new_movie_count=WEEKLY_NEW_MOVIE_COUNT,
    )
    if auto_import_df is not None and not auto_import_df.empty:
        import_summary = import_movie_dataframe(
            movies_df=auto_import_df,
            imported_week=imported_week,
            bucket_week=1,
            add_to_main_catalog=False,
            db_path=db_path,
        )
        if auto_import_path == DEFAULT_REMAINING_NEW_MOVIE_POOL_PATH:
            consume_remaining_new_movie_pool(
                imported_count=len(auto_import_df),
                remaining_pool_path=DEFAULT_REMAINING_NEW_MOVIE_POOL_PATH,
            )

    bucket_state_summary = summarize_bucket_state(db_path=db_path)

    cold_start_pool_df, pool_source = build_cold_start_pool(db_path=db_path)

    result = {
        "imported_week": str(imported_week),
        "import_summary": import_summary,
        "bucket_refresh_summary": bucket_refresh_summary,
        "bucket_state_summary": bucket_state_summary,
        "cold_start_pool_rows": int(len(cold_start_pool_df)),
        "cold_start_pool_source": str(pool_source),
    }
    WEEKLY_UPDATE_LOG_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def load_weekly_new_movies(
    new_movie_path: str | Path,
    weekly_new_movie_count: int = WEEKLY_NEW_MOVIE_COUNT,
) -> pd.DataFrame | None:
    candidate_path = Path(new_movie_path)
    if not candidate_path.exists():
        return None

    new_movie_df = pd.read_csv(candidate_path)
    if new_movie_df.empty:
        return None

    normalized_df = new_movie_df.head(int(weekly_new_movie_count)).copy()
    if "genres" in normalized_df.columns:
        normalized_df["genres"] = (
            normalized_df["genres"].fillna("").astype(str).str.split("|")
        )
    return normalized_df


def consume_remaining_new_movie_pool(
    imported_count: int,
    remaining_pool_path: str | Path = DEFAULT_REMAINING_NEW_MOVIE_POOL_PATH,
) -> None:
    pool_path = Path(remaining_pool_path)
    if not pool_path.exists():
        return

    remaining_df = pd.read_csv(pool_path)
    trimmed_df = remaining_df.iloc[int(imported_count) :].copy()
    trimmed_df.to_csv(pool_path, index=False)


if __name__ == "__main__":
    main()
