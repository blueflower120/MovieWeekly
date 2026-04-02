from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch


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


def parse_sequence(raw_sequence: object) -> list[int]:
    if raw_sequence is None or pd.isna(raw_sequence):
        return []
    if isinstance(raw_sequence, list):
        return [int(item) for item in raw_sequence]

    try:
        parsed = ast.literal_eval(str(raw_sequence))
    except (ValueError, SyntaxError):
        return []

    if not isinstance(parsed, list):
        return []
    return [int(item) for item in parsed]


def pad_sequence(
    sequence: list[int],
    max_len: int,
    padding_value: int = 0,
) -> list[int]:
    truncated_sequence = [int(item) for item in sequence][-max_len:]
    padded_sequence = [int(padding_value)] * max(0, max_len - len(truncated_sequence))
    return padded_sequence + truncated_sequence


def build_padded_sequence_tensor(
    series: pd.Series,
    max_len: int,
    padding_value: int = 0,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    padded_sequences = [
        pad_sequence(parse_sequence(raw_sequence), max_len=max_len, padding_value=padding_value)
        for raw_sequence in series.tolist()
    ]
    return torch.tensor(padded_sequences, dtype=dtype)


def build_tensor(
    values: pd.Series | list[Any],
    dtype: torch.dtype,
) -> torch.Tensor:
    if isinstance(values, pd.Series):
        values = values.tolist()
    return torch.tensor(values, dtype=dtype)


def build_ranked_result(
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


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}
