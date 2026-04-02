from __future__ import annotations

from pathlib import Path

from script.db_code.feedback_repository import (
    add_feedback,
    count_effective_feedback,
    count_feedback_by_type,
)
from script.service_code.recommend_service import refresh_recommendations
from script.service_code.user_state_service import get_user_pipeline_stage, refresh_user_state


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
VALID_FEEDBACK_TYPES = {"rate", "save", "not_interested", "click"}


def submit_feedback(
    user_id: int,
    movie_id: int,
    feedback_type: str,
    rating: float | None = None,
    comment: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    refresh_recommendation: bool = False,
) -> dict[str, object]:
    normalized_feedback_type = normalize_feedback_type(feedback_type)
    inferred_rating = normalize_rating_input(
        feedback_type=normalized_feedback_type,
        rating=rating,
    )

    feedback_id = add_feedback(
        user_id=user_id,
        movie_id=movie_id,
        feedback_type=normalized_feedback_type,
        inferred_rating=inferred_rating,
        comment=comment,
        db_path=db_path,
    )

    current_status = refresh_user_state(user_id=user_id, db_path=db_path)
    feedback_summary = get_feedback_summary(user_id=user_id, db_path=db_path)

    payload: dict[str, object] = {
        "feedback_id": int(feedback_id),
        "user_id": int(user_id),
        "movie_id": int(movie_id),
        "feedback_type": normalized_feedback_type,
        "inferred_rating": inferred_rating,
        "current_status": current_status,
        "feedback_summary": feedback_summary,
    }

    if refresh_recommendation:
        payload["recommendation_payload"] = refresh_recommendations(
            user_id=user_id,
            db_path=db_path,
        )

    return payload


def get_feedback_summary(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int | str]:
    return {
        "effective_feedback_count": int(count_effective_feedback(user_id=user_id, db_path=db_path)),
        "rated_count": int(count_feedback_by_type(user_id=user_id, feedback_type="rate", db_path=db_path)),
        "saved_count": int(count_feedback_by_type(user_id=user_id, feedback_type="save", db_path=db_path)),
        "not_interested_count": int(
            count_feedback_by_type(user_id=user_id, feedback_type="not_interested", db_path=db_path)
        ),
        "click_count": int(count_feedback_by_type(user_id=user_id, feedback_type="click", db_path=db_path)),
        "pipeline_stage": get_user_pipeline_stage(user_id=user_id, db_path=db_path),
    }


def normalize_feedback_type(feedback_type: str) -> str:
    normalized_feedback_type = str(feedback_type).strip().lower()
    if normalized_feedback_type not in VALID_FEEDBACK_TYPES:
        raise ValueError(f"Unsupported feedback_type: {feedback_type}")
    return normalized_feedback_type


def normalize_rating_input(
    feedback_type: str,
    rating: float | None,
) -> float | None:
    if feedback_type == "rate":
        if rating is None:
            raise ValueError("Explicit rating feedback requires rating.")
        return float(rating)
    if feedback_type == "save":
        return 4.0
    if feedback_type == "not_interested":
        return 0.0
    return None

