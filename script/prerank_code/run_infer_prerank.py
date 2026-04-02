from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.prerank_code.data_loader import (
    ensure_prerank_dirs,
    get_test_metrics_path,
    get_valid_metrics_path,
    load_processed_target,
    load_retrieval_result,
    save_prerank_result,
    validate_split,
)
from script.prerank_code.evaluate import (
    evaluate_candidates,
    print_metrics,
    print_rank_summary,
    summarize_target_ranks,
)
from script.prerank_code.feature_builder import build_inference_feature_table
from script.prerank_code.model import (
    build_ranked_result,
    load_model_artifacts,
    predict_scores_with_booster,
)
from script.prerank_code.utils import clip_topk, write_json


VALID_TOPK_LIST = [100, 200, 300, 500, 1000]
TEST_TOPK_LIST = [300]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run prerank inference on valid/test split.")
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["valid", "test"],
        help="Data split for prerank inference.",
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root path. Defaults to repo root.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="lgbm_prerank",
        help="Saved model name prefix.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_prerank_inference(
        split=args.split,
        project_root=args.project_root,
        model_name=args.model_name,
    )


def run_prerank_inference(
    split: str,
    project_root: str | None = None,
    model_name: str = "lgbm_prerank",
) -> None:
    normalized_split = validate_split(split)
    ensure_prerank_dirs(project_root)

    booster, feature_columns = load_model_artifacts(
        output_dir=ensure_prerank_dirs(project_root)["model_dir"],
        model_name=model_name,
    )

    feature_df = build_inference_feature_table(
        split=normalized_split,
        project_root=project_root,
    )
    score_series = predict_scores_with_booster(
        booster=booster,
        feature_df=feature_df,
        feature_columns=feature_columns,
    )
    ranked_df = build_ranked_result(feature_df, score_series)
    target_df = load_processed_target(normalized_split, project_root)

    if normalized_split == "valid":
        run_valid_evaluation(
            ranked_df=ranked_df,
            target_df=target_df,
            project_root=project_root,
        )
    else:
        run_test_evaluation(
            ranked_df=ranked_df,
            target_df=target_df,
            project_root=project_root,
        )


def run_valid_evaluation(
    ranked_df,
    target_df,
    project_root: str | None = None,
) -> None:
    prerank_top1000_df = clip_topk(ranked_df, 1000)
    save_path = save_prerank_result(prerank_top1000_df, "valid", project_root)

    prerank_metrics_df = evaluate_candidates(prerank_top1000_df, target_df, VALID_TOPK_LIST)
    prerank_rank_summary = summarize_target_ranks(prerank_top1000_df, target_df)

    fusion_df = load_retrieval_result("valid", "fusion", project_root)
    fusion_top1000_df = clip_topk(fusion_df, 1000)
    fusion_metrics_df = evaluate_candidates(fusion_top1000_df, target_df, VALID_TOPK_LIST)
    fusion_rank_summary = summarize_target_ranks(fusion_top1000_df, target_df)

    print_metrics(prerank_metrics_df, title="Prerank Metrics")
    print_rank_summary(prerank_rank_summary, title="Prerank Rank Summary")
    print()
    print_metrics(fusion_metrics_df, title="Fusion Metrics")
    print_rank_summary(fusion_rank_summary, title="Fusion Rank Summary")

    metrics_payload = {
        "prerank_metrics": prerank_metrics_df.to_dict(orient="records"),
        "prerank_rank_summary": prerank_rank_summary,
        "fusion_metrics": fusion_metrics_df.to_dict(orient="records"),
        "fusion_rank_summary": fusion_rank_summary,
        "result_path": str(save_path),
    }
    metrics_path = write_json(metrics_payload, get_valid_metrics_path(project_root))

    print()
    print(f"valid_result_path: {save_path}")
    print(f"valid_metrics_path: {metrics_path}")


def run_test_evaluation(
    ranked_df,
    target_df,
    project_root: str | None = None,
) -> None:
    prerank_top300_df = clip_topk(ranked_df, 300)
    save_path = save_prerank_result(prerank_top300_df, "test", project_root)

    prerank_metrics_df = evaluate_candidates(prerank_top300_df, target_df, TEST_TOPK_LIST)
    prerank_rank_summary = summarize_target_ranks(prerank_top300_df, target_df)

    print_metrics(prerank_metrics_df, title="Test Prerank Metrics")
    print_rank_summary(prerank_rank_summary, title="Test Prerank Rank Summary")

    metrics_payload = {
        "prerank_metrics": prerank_metrics_df.to_dict(orient="records"),
        "prerank_rank_summary": prerank_rank_summary,
        "result_path": str(save_path),
    }
    metrics_path = write_json(metrics_payload, get_test_metrics_path(project_root))

    print()
    print(f"test_result_path: {save_path}")
    print(f"test_metrics_path: {metrics_path}")


if __name__ == "__main__":
    main()
