from __future__ import annotations

from pathlib import Path

from script.service_code.cold_start_service import (
    get_cold_start_recommendations,
    onboard_and_recommend,
)
from script.service_code.normal_recommend_service import get_normal_recommendations
from script.service_code.user_state_service import (
    get_effective_feedback_threshold,
    get_user_pipeline_stage,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"


def get_recommendations_for_user(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    pipeline_stage = get_user_pipeline_stage(user_id=user_id, db_path=db_path)
    if pipeline_stage == "cold_start":
        recommendations = get_cold_start_recommendations(user_id=user_id, db_path=db_path)
    else:
        recommendations = get_normal_recommendations(user_id=user_id, db_path=db_path)

    return {
        "user_id": int(user_id),
        "pipeline_stage": pipeline_stage,
        "recommendations": recommendations,
        "feedback_threshold": get_effective_feedback_threshold(),
    }


def onboard_user_and_get_recommendations(
    user_id: int,
    selected_genres: list[str],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    recommendations = onboard_and_recommend(
        user_id=user_id,
        selected_genres=selected_genres,
        db_path=db_path,
    )
    return {
        "user_id": int(user_id),
        "pipeline_stage": "cold_start",
        "recommendations": recommendations,
        "feedback_threshold": get_effective_feedback_threshold(),
    }


def refresh_recommendations(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    return get_recommendations_for_user(user_id=user_id, db_path=db_path)

