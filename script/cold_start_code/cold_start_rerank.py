from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COLD_START_DATA_DIR = PROJECT_ROOT / "data" / "cold_start_data"
RANKED_CANDIDATES_PATH = COLD_START_DATA_DIR / "cold_start_ranked_candidates.csv"
OUTPUT_PATH = COLD_START_DATA_DIR / "cold_start_top10.csv"
CONFIG_OUTPUT_PATH = COLD_START_DATA_DIR / "cold_start_rerank_config.json"


DEFAULT_INPUT_TOPK = 30
DEFAULT_OUTPUT_TOPK = 10
DEFAULT_KEEP_TOPN_STABLE = 2
DEFAULT_MAX_MAIN_GENRE_REPEAT = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Light rerank for cold-start recommendation.")
    parser.add_argument(
        "--input-path",
        type=str,
        default=str(RANKED_CANDIDATES_PATH),
        help="Cold-start ranked candidate CSV path.",
    )
    parser.add_argument(
        "--input-topk",
        type=int,
        default=DEFAULT_INPUT_TOPK,
        help="How many ranked candidates to consider before reranking.",
    )
    parser.add_argument(
        "--output-topk",
        type=int,
        default=DEFAULT_OUTPUT_TOPK,
        help="How many final recommendations to keep.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(OUTPUT_PATH),
        help="Cold-start rerank output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reranked_df = rerank_cold_start_candidates(
        input_path=args.input_path,
        input_topk=args.input_topk,
        output_topk=args.output_topk,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reranked_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    write_config(
        {
            "input_topk": int(args.input_topk),
            "output_topk": int(args.output_topk),
            "keep_topn_stable": DEFAULT_KEEP_TOPN_STABLE,
            "max_main_genre_repeat": DEFAULT_MAX_MAIN_GENRE_REPEAT,
            "output_path": str(output_path),
        }
    )

    print(f"cold_start_top10: {len(reranked_df)} rows")


def rerank_cold_start_candidates(
    input_path: str | Path = RANKED_CANDIDATES_PATH,
    input_topk: int = DEFAULT_INPUT_TOPK,
    output_topk: int = DEFAULT_OUTPUT_TOPK,
) -> pd.DataFrame:
    candidate_df = pd.read_csv(input_path)
    if candidate_df.empty:
        return candidate_df

    candidate_df["genre_list"] = candidate_df["genre_list"].apply(parse_genre_list)
    candidate_df["main_genre"] = candidate_df["main_genre"].fillna("").astype(str).str.strip()
    candidate_df = candidate_df.sort_values(
        by=["cold_start_rank", "movie_id"],
        ascending=[True, True],
    ).head(int(input_topk)).reset_index(drop=True)

    selected_rows: list[pd.Series] = []
    selected_movie_ids: set[int] = set()
    selected_main_genres: Counter[str] = Counter()

    stable_count = min(DEFAULT_KEEP_TOPN_STABLE, len(candidate_df), int(output_topk))
    for _, row in candidate_df.head(stable_count).iterrows():
        movie_id = int(row["movie_id"])
        selected_rows.append(row)
        selected_movie_ids.add(movie_id)
        selected_main_genres[normalize_genre(row["main_genre"])] += 1

    while len(selected_rows) < min(int(output_topk), len(candidate_df)):
        best_row: pd.Series | None = None
        best_score = float("-inf")

        for _, row in candidate_df.iterrows():
            movie_id = int(row["movie_id"])
            if movie_id in selected_movie_ids:
                continue

            adjusted_score = compute_adjusted_score(
                row=row,
                selected_rows=selected_rows,
                selected_main_genres=selected_main_genres,
            )
            if adjusted_score > best_score:
                best_score = adjusted_score
                best_row = row

        if best_row is None:
            break

        selected_rows.append(best_row)
        selected_movie_ids.add(int(best_row["movie_id"]))
        selected_main_genres[normalize_genre(best_row["main_genre"])] += 1

    reranked_df = pd.DataFrame(selected_rows).copy()
    reranked_df["rerank_score"] = [
        compute_adjusted_score(
            row=row,
            selected_rows=[],
            selected_main_genres=Counter(),
            include_selection_penalty=False,
        )
        for _, row in reranked_df.iterrows()
    ]
    reranked_df["rerank_rank"] = range(1, len(reranked_df) + 1)
    return reranked_df.reset_index(drop=True)


def compute_adjusted_score(
    row: pd.Series,
    selected_rows: list[pd.Series],
    selected_main_genres: Counter[str],
    include_selection_penalty: bool = True,
) -> float:
    base_score = float(row.get("cold_start_score", 0.0))
    if not include_selection_penalty:
        return base_score

    adjustment = 0.0
    main_genre = normalize_genre(row.get("main_genre", ""))
    if main_genre and selected_main_genres[main_genre] >= DEFAULT_MAX_MAIN_GENRE_REPEAT:
        adjustment -= 0.08

    if has_high_genre_overlap(row, selected_rows):
        adjustment -= 0.05

    popularity_score = float(row.get("popularity_score", 0.0))
    if popularity_score <= 1.0:
        adjustment -= 0.02

    return base_score + adjustment


def has_high_genre_overlap(row: pd.Series, selected_rows: list[pd.Series]) -> bool:
    target_genres = set(parse_genre_list(row.get("genre_list", [])))
    if not target_genres:
        return False

    for selected_row in selected_rows:
        selected_genres = set(parse_genre_list(selected_row.get("genre_list", [])))
        if not selected_genres:
            continue
        overlap_ratio = len(target_genres & selected_genres) / max(
            1, len(target_genres | selected_genres)
        )
        if overlap_ratio >= 0.75:
            return True
    return False


def parse_genre_list(raw_value: object) -> list[str]:
    if raw_value is None:
        return []
    if isinstance(raw_value, list):
        return [normalize_genre(value) for value in raw_value if normalize_genre(value)]

    raw_text = str(raw_value).strip()
    if not raw_text:
        return []

    if raw_text.startswith("[") and raw_text.endswith("]"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                return [normalize_genre(value) for value in parsed if normalize_genre(value)]
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(raw_text)
                if isinstance(parsed, list):
                    return [normalize_genre(value) for value in parsed if normalize_genre(value)]
            except (ValueError, SyntaxError):
                return []
    if "|" in raw_text:
        return [normalize_genre(value) for value in raw_text.split("|") if normalize_genre(value)]
    normalized_value = normalize_genre(raw_text)
    return [normalized_value] if normalized_value else []


def normalize_genre(raw_value: object) -> str:
    return str(raw_value).strip()


def write_config(config: dict[str, object]) -> None:
    with CONFIG_OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
