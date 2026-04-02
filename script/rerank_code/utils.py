from __future__ import annotations

import ast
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


def save_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    csv_path = Path(path)
    ensure_dir(csv_path.parent)
    df.to_csv(csv_path, index=False)
    return csv_path


def parse_genre_list(raw_genre_list: object) -> list[str]:
    if raw_genre_list is None or pd.isna(raw_genre_list):
        return []
    if isinstance(raw_genre_list, list):
        return [str(item) for item in raw_genre_list if str(item)]
    try:
        parsed = ast.literal_eval(str(raw_genre_list))
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if str(item)]


def deduplicate_result_df(result_df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"userId", "movieId"}
    missing_columns = required_columns.difference(result_df.columns)
    if missing_columns:
        raise ValueError(f"Result DataFrame missing columns: {sorted(missing_columns)}")
    return result_df.drop_duplicates(["userId", "movieId"]).copy()


def build_ranked_result(
    result_df: pd.DataFrame,
    score_column: str = "score",
    rank_column: str = "rank",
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
    ranked_df[rank_column] = ranked_df.groupby("userId").cumcount() + 1
    return ranked_df.reset_index(drop=True)


def clip_topk(result_df: pd.DataFrame, topk: int, rank_column: str = "rank") -> pd.DataFrame:
    if topk <= 0:
        raise ValueError("topk must be a positive integer.")
    if rank_column not in result_df.columns:
        raise ValueError(f"Result DataFrame must contain '{rank_column}' column.")
    return result_df[result_df[rank_column] <= int(topk)].copy().reset_index(drop=True)
