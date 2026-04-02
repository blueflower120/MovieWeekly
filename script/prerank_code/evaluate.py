from __future__ import annotations

from typing import Iterable

import pandas as pd


RESULT_COLUMNS = ["userId", "movieId", "score", "rank"]


def evaluate_candidates(
    candidates_df: pd.DataFrame,
    target_df: pd.DataFrame,
    topk_list: Iterable[int],
) -> pd.DataFrame:
    validated_topk_list = _validate_topk_list(topk_list)
    validated_candidates_df = _validate_candidates_df(candidates_df)
    validated_target_df = _validate_target_df(target_df)

    metrics = [
        _evaluate_at_topk(validated_candidates_df, validated_target_df, topk)
        for topk in validated_topk_list
    ]
    return pd.DataFrame(metrics)


def summarize_target_ranks(
    candidates_df: pd.DataFrame,
    target_df: pd.DataFrame,
) -> dict[str, float | int]:
    validated_candidates_df = _validate_candidates_df(candidates_df)
    validated_target_df = _validate_target_df(target_df)

    hit_df = validated_candidates_df.merge(
        validated_target_df,
        on=["userId", "movieId"],
        how="inner",
    ).drop_duplicates(["userId", "movieId"])

    target_user_count = validated_target_df["userId"].nunique()
    hit_user_count = hit_df["userId"].nunique()

    if hit_df.empty:
        return {
            "target_users": int(target_user_count),
            "hit_users": 0,
            "miss_users": int(target_user_count),
            "avg_rank": 0.0,
            "median_rank": 0.0,
            "p25_rank": 0.0,
            "p75_rank": 0.0,
            "p90_rank": 0.0,
        }

    rank_series = hit_df["rank"].astype(float)
    return {
        "target_users": int(target_user_count),
        "hit_users": int(hit_user_count),
        "miss_users": int(target_user_count - hit_user_count),
        "avg_rank": float(rank_series.mean()),
        "median_rank": float(rank_series.median()),
        "p25_rank": float(rank_series.quantile(0.25)),
        "p75_rank": float(rank_series.quantile(0.75)),
        "p90_rank": float(rank_series.quantile(0.90)),
    }


def print_metrics(metrics_df: pd.DataFrame, title: str | None = None) -> None:
    if title:
        print(title)

    if metrics_df.empty:
        print("No metrics to display.")
        return

    display_df = metrics_df.copy()
    if "recall" in display_df.columns:
        display_df["recall"] = display_df["recall"].map(lambda value: f"{value:.4f}")
    if "avg_candidates" in display_df.columns:
        display_df["avg_candidates"] = display_df["avg_candidates"].map(
            lambda value: f"{value:.2f}"
        )
    print(display_df.to_string(index=False))


def print_rank_summary(rank_summary: dict[str, float | int], title: str | None = None) -> None:
    if title:
        print(title)

    ordered_keys = [
        "target_users",
        "hit_users",
        "miss_users",
        "avg_rank",
        "median_rank",
        "p25_rank",
        "p75_rank",
        "p90_rank",
    ]
    printable_summary = {}
    for key in ordered_keys:
        value = rank_summary.get(key)
        printable_summary[key] = round(value, 4) if isinstance(value, float) else value

    for key, value in printable_summary.items():
        print(f"{key}: {value}")


def _evaluate_at_topk(
    candidates_df: pd.DataFrame,
    target_df: pd.DataFrame,
    topk: int,
) -> dict[str, float | int]:
    topk_candidates_df = candidates_df[candidates_df["rank"] <= topk].copy()
    hit_df = topk_candidates_df.merge(
        target_df[["userId", "movieId"]],
        on=["userId", "movieId"],
        how="inner",
    ).drop_duplicates(["userId", "movieId"])

    target_user_count = target_df["userId"].nunique()
    hit_user_count = hit_df["userId"].nunique()
    avg_candidates = (
        topk_candidates_df.groupby("userId").size().mean() if not topk_candidates_df.empty else 0.0
    )

    recall = hit_user_count / target_user_count if target_user_count else 0.0
    return {
        "topk": int(topk),
        "target_users": int(target_user_count),
        "covered_users": int(topk_candidates_df["userId"].nunique()),
        "hit_users": int(hit_user_count),
        "recall": float(recall),
        "avg_candidates": float(avg_candidates),
    }


def _validate_topk_list(topk_list: Iterable[int]) -> list[int]:
    normalized_topk_list = sorted({int(topk) for topk in topk_list})
    if not normalized_topk_list:
        raise ValueError("topk_list must contain at least one positive integer.")
    if any(topk <= 0 for topk in normalized_topk_list):
        raise ValueError("topk_list must contain only positive integers.")
    return normalized_topk_list


def _validate_candidates_df(candidates_df: pd.DataFrame) -> pd.DataFrame:
    missing_columns = set(RESULT_COLUMNS).difference(candidates_df.columns)
    if missing_columns:
        raise ValueError(
            f"Candidates DataFrame missing required columns: {sorted(missing_columns)}"
        )

    validated_df = candidates_df.loc[:, RESULT_COLUMNS].copy()
    validated_df["userId"] = validated_df["userId"].astype(int)
    validated_df["movieId"] = validated_df["movieId"].astype(int)
    validated_df["score"] = validated_df["score"].astype(float)
    validated_df["rank"] = validated_df["rank"].astype(int)
    return validated_df


def _validate_target_df(target_df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"userId", "movieId"}
    missing_columns = required_columns.difference(target_df.columns)
    if missing_columns:
        raise ValueError(f"Target DataFrame missing required columns: {sorted(missing_columns)}")

    validated_df = target_df.loc[:, ["userId", "movieId"]].drop_duplicates().copy()
    validated_df["userId"] = validated_df["userId"].astype(int)
    validated_df["movieId"] = validated_df["movieId"].astype(int)
    return validated_df
