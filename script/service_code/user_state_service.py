from __future__ import annotations

from pathlib import Path

from script.db_code.feedback_repository import count_effective_feedback
from script.db_code.user_repository import get_user_status, update_user_status


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"

DEFAULT_COLD_START_STATUS = "cold_start"
DEFAULT_NORMAL_STATUS = "normal"
DEFAULT_EFFECTIVE_FEEDBACK_THRESHOLD = 8


def get_effective_feedback_threshold() -> int:
    return DEFAULT_EFFECTIVE_FEEDBACK_THRESHOLD


def is_cold_start_user(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> bool:
    status = get_user_status(user_id=user_id, db_path=db_path)
    if status is None:
        raise ValueError(f"User not found: {user_id}")
    return status == DEFAULT_COLD_START_STATUS


def should_switch_to_normal(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
    feedback_threshold: int = DEFAULT_EFFECTIVE_FEEDBACK_THRESHOLD,
) -> bool:
    current_status = get_user_status(user_id=user_id, db_path=db_path)
    if current_status is None:
        raise ValueError(f"User not found: {user_id}")
    if current_status == DEFAULT_NORMAL_STATUS:
        return False

    effective_feedback_count = count_effective_feedback(user_id=user_id, db_path=db_path)
    return effective_feedback_count >= int(feedback_threshold)


def refresh_user_state(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
    feedback_threshold: int = DEFAULT_EFFECTIVE_FEEDBACK_THRESHOLD,
) -> str:
    current_status = get_user_status(user_id=user_id, db_path=db_path)
    if current_status is None:
        raise ValueError(f"User not found: {user_id}")

    if current_status == DEFAULT_NORMAL_STATUS:
        return DEFAULT_NORMAL_STATUS

    if should_switch_to_normal(
        user_id=user_id,
        db_path=db_path,
        feedback_threshold=feedback_threshold,
    ):
        update_user_status(
            user_id=user_id,
            status=DEFAULT_NORMAL_STATUS,
            db_path=db_path,
        )
        return DEFAULT_NORMAL_STATUS

    return DEFAULT_COLD_START_STATUS


def get_user_pipeline_stage(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
    feedback_threshold: int = DEFAULT_EFFECTIVE_FEEDBACK_THRESHOLD,
) -> str:
    normalized_status = refresh_user_state(
        user_id=user_id,
        db_path=db_path,
        feedback_threshold=feedback_threshold,
    )
    if normalized_status == DEFAULT_NORMAL_STATUS:
        return "normal"
    return "cold_start"

