from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SPLITS = ["valid", "test"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build rerank candidate similarity matrices.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--split", type=str, choices=SPLITS + ["all"], default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_similarity_tables(project_root=args.project_root, split=args.split)


def build_similarity_tables(
    project_root: str | Path | None = None,
    split: str = "all",
) -> None:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    rerank_data_dir = root / "data" / "rerank_data"
    rerank_data_dir.mkdir(parents=True, exist_ok=True)

    selected_splits = SPLITS if split == "all" else [split]
    for current_split in selected_splits:
        similarity_df = build_single_similarity_table(current_split, root)
        output_path = rerank_data_dir / f"{current_split}_rerank_similarity.csv"
        similarity_df.to_csv(output_path, index=False)
        print(f"{current_split}_rows: {len(similarity_df)}")
        print(f"{current_split}_path: {output_path}")


def build_single_similarity_table(
    split: str,
    project_root: Path,
) -> pd.DataFrame:
    rerank_candidate_df = pd.read_csv(project_root / "data" / "rerank_data" / f"{split}_rerank_candidates.csv")
    rerank_candidate_df = rerank_candidate_df.copy()
    rerank_candidate_df["genre_set"] = rerank_candidate_df["genre_list"].map(parse_genres)

    similarity_rows: list[dict[str, object]] = []
    for user_id, user_candidate_df in rerank_candidate_df.groupby("userId", sort=False):
        candidate_rows = list(user_candidate_df.itertuples(index=False))
        for left_index in range(len(candidate_rows)):
            left_row = candidate_rows[left_index]
            for right_index in range(left_index + 1, len(candidate_rows)):
                right_row = candidate_rows[right_index]
                genre_similarity = jaccard_similarity(left_row.genre_set, right_row.genre_set)
                year_sim = year_similarity(left_row.year, right_row.year)
                similarity = 0.8 * genre_similarity + 0.2 * year_sim
                similarity_rows.append(
                    {
                        "userId": int(user_id),
                        "left_movieId": int(left_row.movieId),
                        "right_movieId": int(right_row.movieId),
                        "genre_similarity": float(genre_similarity),
                        "year_similarity": float(year_sim),
                        "similarity": float(similarity),
                    }
                )

    return pd.DataFrame(similarity_rows).sort_values(
        ["userId", "left_movieId", "right_movieId"],
        ascending=[True, True, True],
    ).reset_index(drop=True)


def parse_genres(raw_genre_list: object) -> set[str]:
    if raw_genre_list is None or pd.isna(raw_genre_list):
        return set()
    if isinstance(raw_genre_list, list):
        return {str(item) for item in raw_genre_list if str(item)}
    try:
        parsed = ast.literal_eval(str(raw_genre_list))
    except (ValueError, SyntaxError):
        return set()
    if not isinstance(parsed, list):
        return set()
    return {str(item) for item in parsed if str(item)}


def jaccard_similarity(left_genres: set[str], right_genres: set[str]) -> float:
    if not left_genres or not right_genres:
        return 0.0
    union = left_genres | right_genres
    if not union:
        return 0.0
    return len(left_genres & right_genres) / len(union)


def year_similarity(left_year: object, right_year: object) -> float:
    if pd.isna(left_year) or pd.isna(right_year):
        return 0.0
    return 1.0 / (1.0 + abs(int(left_year) - int(right_year)) / 5.0)


def build_similarity_lookup(similarity_df: pd.DataFrame) -> dict[int, dict[tuple[int, int], float]]:
    lookup: dict[int, dict[tuple[int, int], float]] = {}
    for row in similarity_df.itertuples(index=False):
        user_lookup = lookup.setdefault(int(row.userId), {})
        left_key = (int(row.left_movieId), int(row.right_movieId))
        right_key = (int(row.right_movieId), int(row.left_movieId))
        user_lookup[left_key] = float(row.similarity)
        user_lookup[right_key] = float(row.similarity)
    return lookup


def export_similarity_lookup_json(
    similarity_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    lookup = build_similarity_lookup(similarity_df)
    serializable_lookup = {
        str(user_id): {f"{left}_{right}": value for (left, right), value in user_lookup.items()}
        for user_id, user_lookup in lookup.items()
    }
    output_file = Path(output_path)
    output_file.write_text(json.dumps(serializable_lookup, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_file


if __name__ == "__main__":
    main()
