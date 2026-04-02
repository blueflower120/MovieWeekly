from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COLD_START_DATA_DIR = PROJECT_ROOT / "data" / "cold_start_data"
POOL_PATH = COLD_START_DATA_DIR / "cold_start_candidate_pool.csv"
GENRE_STATS_PATH = COLD_START_DATA_DIR / "genre_popularity_stats.csv"
OUTPUT_PATH = COLD_START_DATA_DIR / "cold_start_ranked_candidates.csv"
CONFIG_OUTPUT_PATH = COLD_START_DATA_DIR / "cold_start_ranker_config.json"


DEFAULT_TOPK = 50
DEFAULT_GENRES = ["Action", "Adventure", "Sci-Fi"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank cold-start candidates by selected genres.")
    parser.add_argument(
        "--genres",
        nargs="+",
        default=DEFAULT_GENRES,
        help="Selected favorite genres, split by spaces.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=DEFAULT_TOPK,
        help="Number of ranked candidates to keep.",
    )
    parser.add_argument(
        "--pool-path",
        type=str,
        default=str(POOL_PATH),
        help="Cold-start candidate pool CSV path.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(OUTPUT_PATH),
        help="Ranked cold-start candidate output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_genres = normalize_selected_genres(args.genres)
    ranked_df = rank_cold_start_candidates(
        selected_genres=selected_genres,
        topk=args.topk,
        pool_path=args.pool_path,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranked_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    write_config(
        {
            "selected_genres": selected_genres,
            "topk": int(args.topk),
            "output_path": str(output_path),
        }
    )

    print(f"selected_genres: {selected_genres}")
    print(f"cold_start_ranked_candidates: {len(ranked_df)} rows")


def rank_cold_start_candidates(
    selected_genres: list[str],
    topk: int = DEFAULT_TOPK,
    pool_path: str | Path = POOL_PATH,
) -> pd.DataFrame:
    if not selected_genres:
        raise ValueError("selected_genres cannot be empty.")

    candidate_df = load_candidate_pool(pool_path)
    if candidate_df.empty:
        return candidate_df

    normalized_selected = normalize_selected_genres(selected_genres)

    candidate_df["genre_overlap_count"] = candidate_df["genre_list"].apply(
        lambda genres: count_genre_overlap(genres, normalized_selected)
    )
    candidate_df["genre_match_ratio"] = candidate_df["genre_overlap_count"] / max(
        1, len(normalized_selected)
    )
    candidate_df["exact_main_genre_hit"] = candidate_df["main_genre"].apply(
        lambda genre: 1 if genre in normalized_selected else 0
    )
    candidate_df["genre_match_score"] = (
        candidate_df["genre_match_ratio"] * 0.7
        + candidate_df["exact_main_genre_hit"] * 0.3
    )

    candidate_df["popularity_norm"] = min_max_normalize(candidate_df["popularity_score"])
    candidate_df["avg_rating_norm"] = min_max_normalize(candidate_df["avg_rating"])
    candidate_df["year_norm"] = recency_normalize(candidate_df["year"])

    candidate_df["cold_start_score"] = (
        0.60 * candidate_df["genre_match_score"]
        + 0.20 * candidate_df["popularity_norm"]
        + 0.15 * candidate_df["avg_rating_norm"]
        + 0.05 * candidate_df["year_norm"]
    )

    ranked_df = candidate_df.sort_values(
        by=[
            "cold_start_score",
            "genre_overlap_count",
            "popularity_score",
            "avg_rating",
            "movie_id",
        ],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)
    ranked_df["cold_start_rank"] = ranked_df.index + 1

    return ranked_df.head(int(topk)).copy()


def load_candidate_pool(pool_path: str | Path = POOL_PATH) -> pd.DataFrame:
    candidate_df = pd.read_csv(pool_path)
    candidate_df["genre_list"] = candidate_df["genre_list"].apply(parse_genre_list)
    candidate_df["main_genre"] = candidate_df["main_genre"].fillna("").astype(str).str.strip()
    candidate_df["year"] = pd.to_numeric(candidate_df["year"], errors="coerce")
    candidate_df["avg_rating"] = pd.to_numeric(candidate_df["avg_rating"], errors="coerce").fillna(0.0)
    candidate_df["rating_count"] = pd.to_numeric(
        candidate_df["rating_count"], errors="coerce"
    ).fillna(0).astype(int)
    candidate_df["popularity_score"] = pd.to_numeric(
        candidate_df["popularity_score"], errors="coerce"
    ).fillna(0.0)
    return candidate_df


def parse_genre_list(raw_value: object) -> list[str]:
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return []

    if isinstance(raw_value, list):
        return [str(value).strip() for value in raw_value if str(value).strip()]

    raw_text = str(raw_value).strip()
    if not raw_text:
        return []

    if raw_text.startswith("[") and raw_text.endswith("]"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                return [str(value).strip() for value in parsed if str(value).strip()]
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(raw_text)
                if isinstance(parsed, list):
                    return [str(value).strip() for value in parsed if str(value).strip()]
            except (ValueError, SyntaxError):
                return []
    if "|" in raw_text:
        return [value.strip() for value in raw_text.split("|") if value.strip()]
    return [raw_text]


def normalize_selected_genres(selected_genres: list[str]) -> list[str]:
    normalized = [str(genre).strip() for genre in selected_genres if str(genre).strip()]
    deduplicated: list[str] = []
    seen = set()
    for genre in normalized:
        lower_genre = genre.lower()
        if lower_genre in seen:
            continue
        seen.add(lower_genre)
        deduplicated.append(genre)
    return deduplicated


def count_genre_overlap(genres: list[str], selected_genres: list[str]) -> int:
    selected_lower = {genre.lower() for genre in selected_genres}
    return sum(1 for genre in genres if genre.lower() in selected_lower)


def min_max_normalize(values: pd.Series) -> pd.Series:
    min_value = float(values.min())
    max_value = float(values.max())
    if max_value <= min_value:
        return pd.Series([0.0] * len(values), index=values.index, dtype=float)
    return (values - min_value) / (max_value - min_value)


def recency_normalize(year_series: pd.Series) -> pd.Series:
    numeric_years = pd.to_numeric(year_series, errors="coerce")
    if numeric_years.notna().sum() == 0:
        return pd.Series([0.0] * len(year_series), index=year_series.index, dtype=float)
    filled_years = numeric_years.fillna(numeric_years.min())
    return min_max_normalize(filled_years)


def write_config(config: dict[str, object]) -> None:
    with CONFIG_OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
