from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SPLITS = ["valid", "test"]
DEFAULT_TOPK = 20
FEATURE_COLUMNS = [
    "movieId",
    "rule_final_score",
    "prerank_score",
    "prerank_rank",
    "content_match",
    "recent_interest_match",
    "recent1_match",
    "recent3_avg_match",
    "popularity_bonus",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build rerank-stage candidate datasets.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--split", type=str, choices=SPLITS + ["all"], default="all")
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_rerank_datasets(
        project_root=args.project_root,
        split=args.split,
        topk=args.topk,
    )


def build_rerank_datasets(
    project_root: str | Path | None = None,
    split: str = "all",
    topk: int = DEFAULT_TOPK,
) -> None:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rerank_data_dir = root / "data" / "rerank_data"
    rerank_data_dir.mkdir(parents=True, exist_ok=True)

    selected_splits = SPLITS if split == "all" else [split]
    for current_split in selected_splits:
        rerank_df = build_single_rerank_dataset(
            split=current_split,
            project_root=root,
            topk=topk,
        )
        output_path = rerank_data_dir / f"{current_split}_rerank_candidates.csv"
        rerank_df.to_csv(output_path, index=False)
        print(f"{current_split}_rows: {len(rerank_df)}")
        print(f"{current_split}_users: {rerank_df['userId'].nunique() if not rerank_df.empty else 0}")
        print(f"{current_split}_path: {output_path}")


def build_single_rerank_dataset(
    split: str,
    project_root: Path,
    topk: int,
) -> pd.DataFrame:
    rank_data_dir = project_root / "data" / "rank_data"
    rank_result_df = pd.read_csv(rank_data_dir / f"{split}_rank_result.csv")
    rank_feature_df = pd.read_csv(rank_data_dir / f"{split}_rank_features.csv")

    topk_result_df = rank_result_df[rank_result_df["rank"] <= int(topk)].copy()
    topk_result_df = topk_result_df.rename(
        columns={
            "score": "rank_score",
            "rank": "rank_rank",
        }
    )

    available_feature_columns = [column for column in FEATURE_COLUMNS if column in rank_feature_df.columns]
    selected_feature_df = rank_feature_df.loc[:, ["userId", *available_feature_columns]].copy()

    merged_df = topk_result_df.merge(
        selected_feature_df,
        on=["userId", "movieId"],
        how="left",
    )

    movie_meta_df = build_movie_meta_df(project_root)
    merged_df = merged_df.merge(movie_meta_df, on="movieId", how="left")
    merged_df.insert(0, "split", split)
    merged_df = merged_df.sort_values(
        ["userId", "rank_rank", "movieId"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    return merged_df


def build_movie_meta_df(project_root: Path) -> pd.DataFrame:
    movies_df = pd.read_csv(project_root / "data" / "raw" / "movies.csv")
    movie_features_dir = project_root / "data" / "processed" / "movie_features"
    train_movie_features_df = pd.read_csv(movie_features_dir / "train_movie_features.csv")

    movie_meta_df = train_movie_features_df.loc[
        :,
        ["movie_id", "genre_list", "year", "rating_count", "avg_rating"],
    ].copy()
    movie_meta_df = movie_meta_df.rename(columns={"movie_id": "movieId"})
    movie_meta_df["genre_list"] = movie_meta_df["genre_list"].map(normalize_genre_list)
    movie_meta_df["main_genre"] = movie_meta_df["genre_list"].map(lambda genre_list: genre_list[0] if genre_list else "")

    title_df = movies_df.loc[:, ["movieId", "title"]].copy()
    return movie_meta_df.merge(title_df, on="movieId", how="left")


def normalize_genre_list(raw_genre_list: object) -> list[str]:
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


if __name__ == "__main__":
    main()
