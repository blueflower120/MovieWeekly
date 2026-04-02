from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def read_json(path: str | Path) -> Any:
    json_path = Path(path)
    with json_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(data: Any, path: str | Path) -> Path:
    json_path = Path(path)
    ensure_dir(json_path.parent)
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    return json_path


def to_int_list(values: pd.Series | list[Any]) -> list[int]:
    return [int(value) for value in values]


def deduplicate_result_df(result_df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"userId", "movieId"}
    missing_columns = required_columns.difference(result_df.columns)
    if missing_columns:
        raise ValueError(f"Result DataFrame missing columns: {sorted(missing_columns)}")

    return result_df.drop_duplicates(["userId", "movieId"]).copy()


def sort_ranked_df(
    result_df: pd.DataFrame,
    score_column: str = "score",
) -> pd.DataFrame:
    required_columns = {"userId", "movieId", score_column}
    missing_columns = required_columns.difference(result_df.columns)
    if missing_columns:
        raise ValueError(f"Result DataFrame missing columns: {sorted(missing_columns)}")

    ranked_df = result_df.copy()
    ranked_df = ranked_df.sort_values(
        ["userId", score_column, "movieId"],
        ascending=[True, False, True],
    )
    ranked_df["rank"] = ranked_df.groupby("userId").cumcount() + 1
    return ranked_df.reset_index(drop=True)


def clip_topk(result_df: pd.DataFrame, topk: int) -> pd.DataFrame:
    if topk <= 0:
        raise ValueError("topk must be a positive integer.")
    if "rank" not in result_df.columns:
        raise ValueError("Result DataFrame must contain 'rank' column.")
    return result_df[result_df["rank"] <= int(topk)].copy().reset_index(drop=True)


def normalize_user_scores(
    df: pd.DataFrame,
    user_column: str = "userId",
    score_column: str = "score",
    output_column: str = "score_norm",
) -> pd.DataFrame:
    required_columns = {user_column, score_column}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"DataFrame missing columns: {sorted(missing_columns)}")

    normalized_df = df.copy()
    normalized_df[output_column] = 0.0

    for _, index_values in normalized_df.groupby(user_column).groups.items():
        score_series = normalized_df.loc[index_values, score_column].astype(float)
        min_score = float(score_series.min())
        max_score = float(score_series.max())
        normalized_df.loc[index_values, output_column] = (
            (score_series - min_score) / (max_score - min_score)
            if max_score > min_score
            else 1.0
        )

    return normalized_df


def save_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    csv_path = Path(path)
    ensure_dir(csv_path.parent)
    df.to_csv(csv_path, index=False)
    return csv_path
