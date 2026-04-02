from __future__ import annotations

from pathlib import Path

import pandas as pd

from script.db_code.feedback_repository import list_user_feedback


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"


def load_base_history(project_root: str | Path | None = None) -> pd.DataFrame:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    history_df = pd.read_csv(root / "data" / "processed" / "dataset" / "train.csv")
    return history_df.loc[:, ["userId", "movieId", "rating", "timestamp"]].copy()


def build_online_user_history_df(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    feedback_rows = list_user_feedback(user_id=user_id, db_path=db_path)
    if not feedback_rows:
        return pd.DataFrame(columns=["userId", "movieId", "rating", "timestamp"])

    normalized_rows: list[dict[str, int | float]] = []
    synthetic_timestamp = 2_000_000_000
    for offset, feedback in enumerate(reversed(feedback_rows)):
        inferred_rating = feedback.get("inferred_rating")
        if inferred_rating is None:
            continue
        normalized_rows.append(
            {
                "userId": int(user_id),
                "movieId": int(feedback["movie_id"]),
                "rating": float(inferred_rating),
                "timestamp": int(synthetic_timestamp + offset),
            }
        )

    return pd.DataFrame(normalized_rows, columns=["userId", "movieId", "rating", "timestamp"])


def build_online_history_context(
    user_id: int,
    project_root: str | Path | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_history_df = load_base_history(project_root=project_root)
    online_history_df = build_online_user_history_df(user_id=user_id, db_path=db_path)
    if online_history_df.empty:
        return base_history_df.copy(), online_history_df
    merged_history_df = pd.concat([base_history_df, online_history_df], ignore_index=True)
    return merged_history_df, online_history_df


def build_online_positive_history_sequence(
    online_history_df: pd.DataFrame,
    max_len: int = 30,
) -> list[int]:
    if online_history_df.empty:
        return []
    positive_df = online_history_df[online_history_df["rating"] >= 4.0].copy()
    if positive_df.empty:
        return []
    positive_df = positive_df.sort_values(["timestamp", "movieId"], ascending=[True, True])
    return positive_df["movieId"].astype(int).tolist()[-int(max_len) :]

