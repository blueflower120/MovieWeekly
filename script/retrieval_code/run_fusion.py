from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.retrieval_code.data_loader import load_retrieval_dataset, validate_split
from script.retrieval_code.evaluate import evaluate_candidates, print_metrics
from script.retrieval_code.fusion import fuse_candidate_files


SOURCE_TOPK_LIST = [200, 400, 600, 800, 1000]
FINAL_TOPK_LIST = [500, 1000, 1500, 2000]
SUPPORTED_SOURCES = ["popular", "itemcf", "usercf", "content", "rule_based"]
DEFAULT_SOURCE_TOPK = {
    "popular": 400,
    "itemcf": 800,
    "usercf": 800,
    "content": 400,
    "rule_based": 400,
}
DEFAULT_SOURCE_WEIGHTS = {
    "popular": 0.5,
    "itemcf": 1.5,
    "usercf": 3.0,
    "content": 0.2,
    "rule_based": 0.1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-source candidate fusion.")
    parser.add_argument(
        "--split",
        required=True,
        choices=["valid", "test"],
        help="Data split to run fusion on.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=1500,
        choices=FINAL_TOPK_LIST,
        help="Number of fused candidates to save per user.",
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=Path("data") / "retrieval_result",
        help="Directory containing single-source candidate files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "retrieval_result",
        help="Directory for saved fusion result.",
    )

    for source in SUPPORTED_SOURCES:
        parser.add_argument(
            f"--{source}-topk",
            type=int,
            default=DEFAULT_SOURCE_TOPK[source],
            choices=SOURCE_TOPK_LIST,
            help=f"Topk to keep from {source} before fusion.",
        )
        parser.add_argument(
            f"--{source}-weight",
            type=float,
            default=DEFAULT_SOURCE_WEIGHTS[source],
            help=f"Weight for {source} in fusion.",
        )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split = validate_split(args.split)
    dataset = load_retrieval_dataset()

    candidate_paths = {
        source: args.candidate_dir / f"{split}_{source}.csv"
        for source in SUPPORTED_SOURCES
    }
    per_source_topk = {
        source: getattr(args, f"{source}_topk")
        for source in SUPPORTED_SOURCES
    }
    source_weights = {
        source: getattr(args, f"{source}_weight")
        for source in SUPPORTED_SOURCES
    }

    fused_df = fuse_candidate_files(
        candidate_paths=candidate_paths,
        per_source_topk=per_source_topk,
        source_weights=source_weights,
        final_topk=args.topk,
    )

    metrics_df = evaluate_candidates(
        candidates_df=fused_df,
        target_df=dataset.get_target_df(split),
        topk_list=[topk for topk in FINAL_TOPK_LIST if topk <= args.topk],
    )
    print_metrics(metrics_df, title=f"fusion {split} metrics")

    output_path = save_fusion_result(
        fused_df=fused_df,
        output_dir=args.output_dir,
        split=split,
    )
    print(f"Saved fusion candidates to: {output_path}")


def save_fusion_result(
    fused_df,
    output_dir: Path,
    split: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}_fusion.csv"
    fused_df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    main()
