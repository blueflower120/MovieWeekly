from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from script.db_code.recommendation_repository import replace_user_recommendations
from script.service_code.online_prerank_service import run_online_prerank
from script.service_code.online_rank_service import run_online_rank
from script.service_code.online_rerank_service import run_online_rerank


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
DEFAULT_PIPELINE_STAGE = "normal_recommend"


def get_normal_recommendations(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
    persist_result: bool = True,
) -> list[dict[str, object]]:
    prerank_outputs = run_online_prerank(
        user_id=user_id,
        db_path=db_path,
    )
    prerank_ranked_df = prerank_outputs["prerank_ranked_df"]
    online_history_df = prerank_outputs["online_history_df"]
    if prerank_ranked_df.empty:
        return []

    rank_ranked_df = run_online_rank(
        prerank_ranked_df=prerank_ranked_df,
        online_history_df=online_history_df,
    )
    if rank_ranked_df.empty:
        return []

    reranked_df = run_online_rerank(rank_ranked_df=rank_ranked_df)
    if reranked_df.empty:
        return []

    recommendation_records = dataframe_to_recommendation_records(reranked_df)
    if persist_result:
        replace_user_recommendations(
            user_id=user_id,
            recommendations=recommendation_records,
            pipeline_stage=DEFAULT_PIPELINE_STAGE,
            source_split="online",
            is_cold_start=False,
            db_path=db_path,
        )
    return recommendation_records


def dataframe_to_recommendation_records(result_df: pd.DataFrame) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in result_df.itertuples(index=False):
        genre_list = parse_genre_list(getattr(row, "genre_list", "[]"))
        records.append(
            {
                "movie_id": int(row.movieId),
                "score": float(getattr(row, "final_score", getattr(row, "rank_score", 0.0))),
                "rank_position": int(getattr(row, "final_rank", getattr(row, "rank_rank", 0))),
                "title": str(getattr(row, "title", "")),
                "year": None if pd.isna(getattr(row, "year", None)) else int(getattr(row, "year")),
                "genres": json.dumps(genre_list, ensure_ascii=False),
                "main_genre": str(getattr(row, "main_genre", "")),
                "link": getattr(row, "link", None),
                "source": "online_pipeline",
                "avg_rating": float(getattr(row, "avg_rating", 0.0))
                if pd.notna(getattr(row, "avg_rating", None))
                else 0.0,
                "rating_count": int(getattr(row, "rating_count", 0))
                if pd.notna(getattr(row, "rating_count", None))
                else 0,
            }
        )
    return records


def parse_genre_list(raw_value: object) -> list[str]:
    if raw_value is None:
        return []
    if isinstance(raw_value, list):
        return [str(item).strip() for item in raw_value if str(item).strip()]

    raw_text = str(raw_value).strip()
    if not raw_text:
        return []
    if raw_text.startswith("[") and raw_text.endswith("]"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    if "|" in raw_text:
        return [part.strip() for part in raw_text.split("|") if part.strip()]
    return [raw_text]

