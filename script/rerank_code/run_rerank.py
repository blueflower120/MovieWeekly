from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.prerank_code.data_loader import load_processed_target  # noqa: E402
from script.rerank_code.evaluate import evaluate_rerank, print_metrics  # noqa: E402
from script.rerank_code.mmr import MMRConfig, rerank_user_candidates  # noqa: E402
from script.rerank_code.rerank_rules import (  # noqa: E402
    RerankRuleConfig,
    build_user_similarity_lookup,
)
from script.rerank_code.utils import ensure_dir, save_dataframe, write_json  # noqa: E402


SPLITS = ["valid", "test"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rerank stage with conservative MMR + rules.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--split", type=str, required=True, choices=SPLITS)
    parser.add_argument("--output-topk", type=int, default=10)
    parser.add_argument("--lambda-relevance", type=float, default=0.85)
    parser.add_argument("--keep-topn-stable", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_rerank(
        project_root=args.project_root,
        split=args.split,
        output_topk=args.output_topk,
        lambda_relevance=args.lambda_relevance,
        keep_topn_stable=args.keep_topn_stable,
    )


def run_rerank(
    project_root: str | Path | None = None,
    split: str = "valid",
    output_topk: int = 10,
    lambda_relevance: float = 0.85,
    keep_topn_stable: int = 3,
) -> None:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rerank_data_dir = root / "data" / "rerank_data"
    artifacts_dir = ensure_dir(rerank_data_dir / "artifacts")

    candidate_df = pd.read_csv(rerank_data_dir / f"{split}_rerank_candidates.csv")
    similarity_df = pd.read_csv(rerank_data_dir / f"{split}_rerank_similarity.csv")

    mmr_config = MMRConfig(
        lambda_relevance=float(lambda_relevance),
        output_topk=int(output_topk),
        keep_topn_stable=int(keep_topn_stable),
    )
    rule_config = RerankRuleConfig(keep_topn_stable=int(keep_topn_stable))

    reranked_frames: list[pd.DataFrame] = []
    for user_id, user_candidate_df in candidate_df.groupby("userId", sort=False):
        similarity_lookup = build_user_similarity_lookup(similarity_df, int(user_id))
        reranked_user_df = rerank_user_candidates(
            user_candidate_df=user_candidate_df,
            similarity_lookup=similarity_lookup,
            mmr_config=mmr_config,
            rule_config=rule_config,
        )
        reranked_user_df["userId"] = int(user_id)
        reranked_frames.append(reranked_user_df)

    reranked_df = pd.concat(reranked_frames, ignore_index=True) if reranked_frames else pd.DataFrame()
    reranked_df = reranked_df.rename(columns={"rerank_rank": "rank", "pre_rerank_score": "score"})

    result_columns = [
        "split",
        "userId",
        "movieId",
        "score",
        "rank",
        "rank_score",
        "rank_rank",
        "prerank_score",
        "prerank_rank",
        "rule_final_score",
        "main_genre",
        "genre_list",
        "year",
        "rating_count",
        "avg_rating",
        "title",
    ]
    available_result_columns = [column for column in result_columns if column in reranked_df.columns]
    reranked_df = reranked_df.loc[:, available_result_columns].sort_values(
        ["userId", "rank", "movieId"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    result_path = save_dataframe(reranked_df, rerank_data_dir / f"{split}_rerank_result.csv")

    target_df = load_processed_target(split=split, project_root=root)
    metrics_df = evaluate_rerank(reranked_df, target_df, topk_list=[10])
    print_metrics(metrics_df, title=f"{split.title()} Rerank Metrics")

    metrics_payload = {
        "split": split,
        "output_topk": int(output_topk),
        "lambda_relevance": float(lambda_relevance),
        "keep_topn_stable": int(keep_topn_stable),
        "metrics": metrics_df.to_dict(orient="records"),
        "result_path": str(result_path),
    }
    metrics_path = write_json(metrics_payload, artifacts_dir / f"{split}_rerank_metrics.json")

    print(f"{split}_rerank_result_path: {result_path}")
    print(f"{split}_rerank_metrics_path: {metrics_path}")


if __name__ == "__main__":
    main()
