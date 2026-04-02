from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from script.rerank_code.rerank_rules import (
    RerankRuleConfig,
    apply_rule_adjustment,
    max_similarity_to_selected,
)


@dataclass
class MMRConfig:
    lambda_relevance: float = 0.85
    output_topk: int = 10
    keep_topn_stable: int = 3


def rerank_user_candidates(
    user_candidate_df: pd.DataFrame,
    similarity_lookup: dict[tuple[int, int], float],
    mmr_config: MMRConfig | None = None,
    rule_config: RerankRuleConfig | None = None,
) -> pd.DataFrame:
    if user_candidate_df.empty:
        return user_candidate_df.copy()

    mmr_config = mmr_config or MMRConfig()
    rule_config = rule_config or RerankRuleConfig(
        keep_topn_stable=mmr_config.keep_topn_stable,
    )

    candidate_df = user_candidate_df.sort_values(
        ["rank_rank", "movieId"],
        ascending=[True, True],
    ).reset_index(drop=True)

    selected_rows: list[pd.Series] = []
    remaining_rows = [row for _, row in candidate_df.iterrows()]

    stable_topn = min(mmr_config.keep_topn_stable, mmr_config.output_topk, len(remaining_rows))
    for _ in range(stable_topn):
        selected_rows.append(remaining_rows.pop(0))

    while remaining_rows and len(selected_rows) < mmr_config.output_topk:
        current_position = len(selected_rows) + 1
        best_index = None
        best_score = None

        for row_index, candidate_row in enumerate(remaining_rows):
            relevance_score = compute_relevance_score(candidate_row)
            diversity_penalty = (
                max_similarity_to_selected(
                    candidate_movie_id=int(candidate_row["movieId"]),
                    selected_rows=selected_rows,
                    similarity_lookup=similarity_lookup,
                )
                if selected_rows
                else 0.0
            )
            mmr_score = (
                mmr_config.lambda_relevance * relevance_score
                - (1.0 - mmr_config.lambda_relevance) * diversity_penalty
            )
            rule_adjustment = apply_rule_adjustment(
                candidate_row=candidate_row,
                selected_rows=selected_rows,
                similarity_lookup=similarity_lookup,
                config=rule_config,
                current_position=current_position,
            )
            final_score = mmr_score + rule_adjustment

            if best_score is None or final_score > best_score:
                best_score = final_score
                best_index = row_index

        if best_index is None:
            break
        selected_rows.append(remaining_rows.pop(best_index))

    reranked_df = pd.DataFrame(selected_rows).copy()
    reranked_df["rerank_rank"] = range(1, len(reranked_df) + 1)
    reranked_df = reranked_df.rename(columns={"rank_score": "pre_rerank_score"})
    reranked_df = reranked_df.sort_values("rerank_rank").reset_index(drop=True)
    return reranked_df


def compute_relevance_score(candidate_row: pd.Series) -> float:
    rank_score = float(candidate_row.get("rank_score", 0.0) or 0.0)
    prerank_score = float(candidate_row.get("prerank_score", 0.0) or 0.0)
    rule_score = float(candidate_row.get("rule_final_score", 0.0) or 0.0)
    content_score = float(candidate_row.get("content_match", 0.0) or 0.0)
    recent_score = float(candidate_row.get("recent_interest_match", 0.0) or 0.0)

    return (
        0.70 * rank_score
        + 0.15 * prerank_score
        + 0.05 * rule_score
        + 0.05 * content_score
        + 0.05 * recent_score
    )
