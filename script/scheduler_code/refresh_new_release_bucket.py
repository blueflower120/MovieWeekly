from __future__ import annotations

from pathlib import Path

from script.db_code.new_release_repository import (
    list_new_release_bucket,
    rotate_new_release_bucket,
)
from script.service_code.movie_import_service import move_movies_into_main_catalog


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"


def refresh_new_release_bucket(
    imported_week: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    before_bucket_rows = list_new_release_bucket(db_path=db_path)
    moved_movie_ids = rotate_new_release_bucket(
        imported_week=imported_week,
        db_path=db_path,
    )
    moved_count = move_movies_into_main_catalog(
        movie_ids=moved_movie_ids,
        db_path=db_path,
    )
    after_bucket_rows = list_new_release_bucket(db_path=db_path)

    return {
        "imported_week": str(imported_week),
        "before_bucket_size": int(len(before_bucket_rows)),
        "after_bucket_size": int(len(after_bucket_rows)),
        "moved_to_main_catalog_count": int(moved_count),
        "moved_movie_ids": [int(movie_id) for movie_id in moved_movie_ids],
    }


def summarize_bucket_state(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    bucket_rows = list_new_release_bucket(db_path=db_path)
    week_count_map = {1: 0, 2: 0, 3: 0}
    for row in bucket_rows:
        bucket_week = int(row["bucket_week"])
        week_count_map[bucket_week] = week_count_map.get(bucket_week, 0) + 1
    return {
        "week_1_count": int(week_count_map.get(1, 0)),
        "week_2_count": int(week_count_map.get(2, 0)),
        "week_3_count": int(week_count_map.get(3, 0)),
        "total_count": int(sum(week_count_map.values())),
    }

