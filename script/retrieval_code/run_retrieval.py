from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.retrieval_code.data_loader import load_retrieval_dataset, validate_split
from script.retrieval_code.evaluate import evaluate_candidates, print_metrics
from script.retrieval_code.retrievers.base import BaseRetriever
from script.retrieval_code.retrievers.content import ContentRetriever
from script.retrieval_code.retrievers.itemCF import ItemCFRetriever
from script.retrieval_code.retrievers.popular import PopularRetriever
from script.retrieval_code.retrievers.rule_based import RuleBasedRetriever
from script.retrieval_code.retrievers.userCF import UserCFRetriever


EVAL_TOPK_LIST = [200, 400, 600, 800, 1000]
SUPPORTED_METHODS = {
    "content": ContentRetriever,
    "itemcf": ItemCFRetriever,
    "popular": PopularRetriever,
    "rule_based": RuleBasedRetriever,
    "usercf": UserCFRetriever,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single retrieval method.")
    parser.add_argument(
        "--method",
        required=True,
        choices=sorted(SUPPORTED_METHODS),
        help="Retrieval method name.",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["valid", "test"],
        help="Data split to run retrieval on.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=max(EVAL_TOPK_LIST),
        choices=EVAL_TOPK_LIST,
        help="Number of candidates to save per user.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "retrieval_result",
        help="Directory for saved candidate files.",
    )
    return parser.parse_args()


def build_retriever(method: str) -> BaseRetriever:
    retriever_cls = SUPPORTED_METHODS[method]
    return retriever_cls()


def main() -> None:
    args = parse_args()
    split = validate_split(args.split)

    dataset = load_retrieval_dataset()
    retriever = build_retriever(args.method)
    movie_features_df = dataset.get_movie_features_df(split)
    retriever.fit(dataset.train_df, movie_features_df)

    candidates_df = retriever.retrieve(
        user_ids=dataset.get_user_ids(split),
        history_df=dataset.get_history_df(split),
        topk=args.topk,
    )

    metrics_df = evaluate_candidates(
        candidates_df=candidates_df,
        target_df=dataset.get_target_df(split),
        topk_list=[topk for topk in EVAL_TOPK_LIST if topk <= args.topk],
    )
    print_metrics(metrics_df, title=f"{args.method} {split} metrics")

    output_path = save_candidates(
        candidates_df=candidates_df,
        output_dir=args.output_dir,
        split=split,
        method=args.method,
    )
    print(f"Saved candidates to: {output_path}")


def save_candidates(
    candidates_df,
    output_dir: Path,
    split: str,
    method: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}_{method}.csv"
    candidates_df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    main()
