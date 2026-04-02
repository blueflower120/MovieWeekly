from __future__ import annotations

from pathlib import Path

import pandas as pd

from script.prerank_code.feature_builder import build_feature_table
from script.prerank_code.model import (
    build_ranked_result,
    load_model_artifacts,
    predict_scores_with_booster,
)
from script.service_code.online_retrieval_service import build_online_retrieval_candidates


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"


def run_online_prerank(
    user_id: int,
    project_root: str | Path | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    retrieval_topk: int = 1500,
    prerank_topk: int = 300,
    model_name: str = "lgbm_prerank",
) -> dict[str, object]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    candidate_dfs, history_df, online_history_df, movie_features_df = build_online_retrieval_candidates(
        user_id=user_id,
        project_root=root,
        db_path=db_path,
        topk=retrieval_topk,
    )
    prerank_feature_df = build_feature_table(
        candidate_dfs=candidate_dfs,
        history_df=history_df,
        movie_features_df=movie_features_df,
    )
    if prerank_feature_df.empty:
        return {
            "history_df": history_df,
            "online_history_df": online_history_df,
            "movie_features_df": movie_features_df,
            "prerank_feature_df": prerank_feature_df,
            "prerank_ranked_df": pd.DataFrame(),
        }

    booster, feature_columns = load_model_artifacts(
        output_dir=root / "data" / "prerank_data" / "model",
        model_name=model_name,
    )
    score_series = predict_scores_with_booster(
        booster=booster,
        feature_df=prerank_feature_df,
        feature_columns=feature_columns,
    )
    prerank_ranked_df = build_ranked_result(prerank_feature_df, score_series)
    prerank_ranked_df = prerank_ranked_df[prerank_ranked_df["rank"] <= int(prerank_topk)].copy()
    return {
        "history_df": history_df,
        "online_history_df": online_history_df,
        "movie_features_df": movie_features_df,
        "prerank_feature_df": prerank_feature_df,
        "prerank_ranked_df": prerank_ranked_df,
    }

