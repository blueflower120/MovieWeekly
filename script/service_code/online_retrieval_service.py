from __future__ import annotations

from pathlib import Path

import pandas as pd

from script.prerank_code.feature_builder import build_training_movie_features
from script.retrieval_code.retrievers.content import ContentRetriever
from script.retrieval_code.retrievers.itemCF import ItemCFRetriever
from script.retrieval_code.retrievers.popular import PopularRetriever
from script.retrieval_code.retrievers.rule_based import RuleBasedRetriever
from script.retrieval_code.retrievers.userCF import UserCFRetriever
from script.service_code.online_history_builder import build_online_history_context


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
DEFAULT_RETRIEVAL_TOPK = 1500


def build_online_retrieval_candidates(
    user_id: int,
    project_root: str | Path | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    topk: int = DEFAULT_RETRIEVAL_TOPK,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    history_df, online_history_df = build_online_history_context(
        user_id=user_id,
        project_root=root,
        db_path=db_path,
    )
    movie_features_df = build_training_movie_features(root=root, history_df=history_df)

    retrievers = {
        "popular": PopularRetriever(),
        "rule_based": RuleBasedRetriever(),
        "content": ContentRetriever(),
        "itemcf": ItemCFRetriever(),
        "usercf": UserCFRetriever(),
    }

    candidate_dfs: dict[str, pd.DataFrame] = {}
    for source, retriever in retrievers.items():
        retriever.fit(history_df, movie_features_df)
        candidate_dfs[source] = retriever.retrieve(
            user_ids=[int(user_id)],
            history_df=history_df,
            topk=int(topk),
        )

    return candidate_dfs, history_df, online_history_df, movie_features_df

