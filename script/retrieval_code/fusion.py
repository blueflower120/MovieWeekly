from __future__ import annotations

from pathlib import Path

import pandas as pd

from script.retrieval_code.retrievers.base import RESULT_COLUMNS


def load_candidate_file(candidate_path: str | Path) -> pd.DataFrame:
    candidate_df = pd.read_csv(candidate_path)
    return validate_candidates_df(candidate_df)


def fuse_candidate_files(
    candidate_paths: dict[str, str | Path],
    per_source_topk: dict[str, int],
    source_weights: dict[str, float],
    final_topk: int,
) -> pd.DataFrame:
    candidate_dfs = {
        source: load_candidate_file(path)
        for source, path in candidate_paths.items()
    }
    return fuse_candidates(
        candidate_dfs=candidate_dfs,
        per_source_topk=per_source_topk,
        source_weights=source_weights,
        final_topk=final_topk,
    )


def fuse_candidates(
    candidate_dfs: dict[str, pd.DataFrame],
    per_source_topk: dict[str, int],
    source_weights: dict[str, float],
    final_topk: int,
) -> pd.DataFrame:
    if final_topk <= 0:
        raise ValueError("final_topk must be a positive integer.")

    prepared_frames: list[pd.DataFrame] = []
    for source, candidate_df in candidate_dfs.items():
        validated_df = validate_candidates_df(candidate_df)
        trimmed_df = _trim_to_source_topk(
            candidates_df=validated_df,
            topk=per_source_topk.get(source, final_topk),
        )
        if trimmed_df.empty:
            continue

        normalized_df = _normalize_scores_by_user(trimmed_df)
        normalized_df["weighted_score"] = normalized_df["normalized_score"] * float(
            source_weights.get(source, 1.0)
        )
        prepared_frames.append(
            normalized_df.loc[:, ["userId", "movieId", "weighted_score", "source"]].rename(
                columns={"weighted_score": "score"}
            )
        )

    if not prepared_frames:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    fused_df = pd.concat(prepared_frames, ignore_index=True)
    fused_df = (
        fused_df.groupby(["userId", "movieId"], as_index=False)
        .agg(
            score=("score", "sum"),
            source=("source", lambda values: "|".join(sorted(set(values)))),
        )
        .sort_values(["userId", "score", "movieId"], ascending=[True, False, True])
    )
    fused_df = fused_df.groupby("userId", group_keys=False).head(final_topk).copy()
    fused_df["rank"] = fused_df.groupby("userId").cumcount() + 1
    return fused_df.loc[:, RESULT_COLUMNS].reset_index(drop=True)


def validate_candidates_df(candidates_df: pd.DataFrame) -> pd.DataFrame:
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
    validated_df["source"] = validated_df["source"].astype(str)
    return validated_df


def _trim_to_source_topk(candidates_df: pd.DataFrame, topk: int) -> pd.DataFrame:
    if topk <= 0:
        raise ValueError("Per-source topk must be a positive integer.")
    return candidates_df[candidates_df["rank"] <= topk].copy()


def _normalize_scores_by_user(candidates_df: pd.DataFrame) -> pd.DataFrame:
    normalized_frames: list[pd.DataFrame] = []
    for _, user_df in candidates_df.groupby("userId", sort=False):
        normalized_user_df = user_df.copy()
        min_score = float(normalized_user_df["score"].min())
        max_score = float(normalized_user_df["score"].max())
        if max_score > min_score:
            normalized_user_df["normalized_score"] = (
                normalized_user_df["score"] - min_score
            ) / (max_score - min_score)
        else:
            normalized_user_df["normalized_score"] = 1.0
        normalized_frames.append(normalized_user_df)

    if not normalized_frames:
        return candidates_df.copy()
    return pd.concat(normalized_frames, ignore_index=True)
