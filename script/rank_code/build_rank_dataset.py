from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.prerank_code.feature_builder import (  # noqa: E402
    build_inference_feature_table,
    build_training_feature_table,
)
from script.prerank_code.model import (  # noqa: E402
    build_ranked_result,
    load_model_artifacts,
    predict_scores_with_booster,
)


DEFAULT_TOPK = 300
SPLITS = ["train", "valid", "test"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build rank-stage candidate datasets.")
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root path. Defaults to repo root.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=DEFAULT_TOPK,
        help="Top-k candidates kept after prerank reranking.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=SPLITS + ["all"],
        default="all",
        help="Which split to build.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="lgbm_prerank",
        help="Saved prerank model name prefix.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_rank_datasets(
        project_root=args.project_root,
        topk=args.topk,
        split=args.split,
        model_name=args.model_name,
    )


def build_rank_datasets(
    project_root: str | Path | None = None,
    topk: int = DEFAULT_TOPK,
    split: str = "all",
    model_name: str = "lgbm_prerank",
) -> None:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rank_data_dir = root / "data" / "rank_data"
    rank_data_dir.mkdir(parents=True, exist_ok=True)

    booster, feature_columns = load_model_artifacts(
        output_dir=root / "data" / "prerank_data" / "model",
        model_name=model_name,
    )

    selected_splits = SPLITS if split == "all" else [split]
    for current_split in selected_splits:
        rank_df = build_single_rank_dataset(
            split=current_split,
            booster=booster,
            feature_columns=feature_columns,
            project_root=root,
            topk=topk,
        )
        output_path = rank_data_dir / f"{current_split}_rank_candidates.csv"
        rank_df.to_csv(output_path, index=False)
        print(f"{current_split}_rows: {len(rank_df)}")
        print(f"{current_split}_users: {rank_df['userId'].nunique() if not rank_df.empty else 0}")
        print(f"{current_split}_path: {output_path}")


def build_single_rank_dataset(
    split: str,
    booster,
    feature_columns: list[str],
    project_root: Path,
    topk: int,
) -> pd.DataFrame:
    if split == "train":
        feature_df = build_training_feature_table(project_root=project_root)
    elif split in {"valid", "test"}:
        feature_df = build_inference_feature_table(split=split, project_root=project_root)
    else:
        raise ValueError(f"Unsupported split: {split}")

    score_series = predict_scores_with_booster(
        booster=booster,
        feature_df=feature_df,
        feature_columns=feature_columns,
    )
    ranked_df = build_ranked_result(feature_df, score_series)
    ranked_df = ranked_df[ranked_df["rank"] <= int(topk)].copy()
    ranked_df = ranked_df.rename(
        columns={
            "score": "prerank_score",
            "rank": "prerank_rank",
        }
    )

    merged_df = ranked_df.merge(feature_df, on=["userId", "movieId"], how="left")
    merged_df.insert(0, "split", split)
    merged_df = merged_df.sort_values(
        ["userId", "prerank_rank", "movieId"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    return merged_df


if __name__ == "__main__":
    main()
