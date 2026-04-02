from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
RAW_MOVIES_PATH = PROJECT_ROOT / "data" / "raw" / "movies.csv"
RAW_LINKS_PATH = PROJECT_ROOT / "data" / "raw" / "links.csv"
RAW_RATINGS_PATH = PROJECT_ROOT / "data" / "raw" / "ratings.csv"
COLD_START_DATA_DIR = PROJECT_ROOT / "data" / "cold_start_data"
POOL_OUTPUT_PATH = COLD_START_DATA_DIR / "cold_start_candidate_pool.csv"
GENRE_STATS_OUTPUT_PATH = COLD_START_DATA_DIR / "genre_popularity_stats.csv"
CONFIG_OUTPUT_PATH = COLD_START_DATA_DIR / "cold_start_pool_config.json"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def main() -> None:
    COLD_START_DATA_DIR.mkdir(parents=True, exist_ok=True)

    movie_pool_df, source_mode = build_cold_start_pool()
    genre_stats_df = build_genre_stats(movie_pool_df)

    movie_pool_df.to_csv(POOL_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    genre_stats_df.to_csv(GENRE_STATS_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    write_config(
        {
            "pool_source": source_mode,
            "pool_rows": int(len(movie_pool_df)),
            "genre_stats_rows": int(len(genre_stats_df)),
            "pool_output_path": str(POOL_OUTPUT_PATH),
            "genre_stats_output_path": str(GENRE_STATS_OUTPUT_PATH),
        }
    )

    print(f"cold_start_pool: {len(movie_pool_df)} rows")
    print(f"genre_popularity_stats: {len(genre_stats_df)} rows")
    print(f"pool_source: {source_mode}")


def build_cold_start_pool(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[pd.DataFrame, str]:
    sqlite_pool_df = try_load_movies_from_sqlite(db_path=db_path)
    if sqlite_pool_df is not None and not sqlite_pool_df.empty:
        normalized_df = normalize_pool_dataframe(sqlite_pool_df)
        return normalized_df, "sqlite"

    csv_pool_df = build_pool_from_csv()
    normalized_df = normalize_pool_dataframe(csv_pool_df)
    return normalized_df, "csv_fallback"


def try_load_movies_from_sqlite(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame | None:
    if not Path(db_path).exists():
        return None

    query = """
        SELECT
            m.movie_id,
            m.title,
            m.year,
            m.genres,
            m.main_genre,
            m.link,
            m.poster_url,
            m.source,
            m.in_main_catalog,
            COALESCE(ms.avg_rating, 0.0) AS avg_rating,
            COALESCE(ms.rating_count, 0) AS rating_count,
            COALESCE(ms.popularity_score, 0.0) AS popularity_score
        FROM movies AS m
        LEFT JOIN movie_stats AS ms
            ON m.movie_id = ms.movie_id
        WHERE m.in_main_catalog = 1
        ORDER BY ms.popularity_score DESC, ms.rating_count DESC, m.movie_id ASC
    """
    with get_connection(db_path) as connection:
        movies_df = pd.read_sql_query(query, connection)
    if movies_df.empty:
        return None
    return movies_df


def build_pool_from_csv() -> pd.DataFrame:
    movies_df = pd.read_csv(RAW_MOVIES_PATH)
    links_df = pd.read_csv(RAW_LINKS_PATH)
    ratings_df = pd.read_csv(RAW_RATINGS_PATH, usecols=["movieId", "rating"])

    movie_meta_df = movies_df.rename(columns={"movieId": "movie_id"}).copy()
    movie_meta_df["title"] = movie_meta_df["title"].astype(str).str.strip()
    movie_meta_df["year"] = movie_meta_df["title"].apply(extract_year)
    movie_meta_df["genres"] = movie_meta_df["genres"].fillna("").astype(str)
    movie_meta_df["genre_list"] = movie_meta_df["genres"].apply(parse_genres)
    movie_meta_df["main_genre"] = movie_meta_df["genre_list"].apply(
        lambda genres: genres[0] if genres else ""
    )

    links_df = links_df.rename(columns={"movieId": "movie_id"})
    links_df["link"] = links_df.apply(build_movie_link_from_links_row, axis=1)

    stats_df = (
        ratings_df.groupby("movieId", as_index=False)
        .agg(avg_rating=("rating", "mean"), rating_count=("rating", "count"))
        .rename(columns={"movieId": "movie_id"})
    )
    stats_df["popularity_score"] = (
        stats_df["rating_count"] * 0.7 + stats_df["avg_rating"] * 10.0 * 0.3
    )

    pool_df = movie_meta_df.merge(
        stats_df,
        on="movie_id",
        how="left",
    ).merge(
        links_df[["movie_id", "link"]],
        on="movie_id",
        how="left",
    )

    pool_df["poster_url"] = None
    pool_df["source"] = "base"
    pool_df["in_main_catalog"] = 1
    pool_df["avg_rating"] = pool_df["avg_rating"].fillna(0.0)
    pool_df["rating_count"] = pool_df["rating_count"].fillna(0).astype(int)
    pool_df["popularity_score"] = pool_df["popularity_score"].fillna(0.0)

    return pool_df[
        [
            "movie_id",
            "title",
            "year",
            "genres",
            "main_genre",
            "link",
            "poster_url",
            "source",
            "in_main_catalog",
            "avg_rating",
            "rating_count",
            "popularity_score",
        ]
    ].copy()


def normalize_pool_dataframe(pool_df: pd.DataFrame) -> pd.DataFrame:
    normalized_df = pool_df.copy()
    normalized_df["movie_id"] = normalized_df["movie_id"].astype(int)
    normalized_df["title"] = normalized_df["title"].fillna("").astype(str).str.strip()
    normalized_df["year"] = pd.to_numeric(normalized_df["year"], errors="coerce").astype("Int64")
    normalized_df["genres"] = normalized_df["genres"].apply(normalize_genres_value)
    normalized_df["genre_list"] = normalized_df["genres"].apply(parse_genres)
    normalized_df["genre_count"] = normalized_df["genre_list"].apply(len)
    normalized_df["main_genre"] = normalized_df.apply(
        lambda row: row["main_genre"] if str(row["main_genre"]).strip() else (row["genre_list"][0] if row["genre_list"] else ""),
        axis=1,
    )
    normalized_df["link"] = normalized_df["link"].where(
        normalized_df["link"].notna(), None
    )
    normalized_df["poster_url"] = normalized_df["poster_url"].where(
        normalized_df["poster_url"].notna(), None
    )
    normalized_df["source"] = normalized_df["source"].fillna("base").astype(str)
    normalized_df["in_main_catalog"] = (
        pd.to_numeric(normalized_df["in_main_catalog"], errors="coerce")
        .fillna(1)
        .astype(int)
    )
    normalized_df["avg_rating"] = (
        pd.to_numeric(normalized_df["avg_rating"], errors="coerce").fillna(0.0)
    )
    normalized_df["rating_count"] = (
        pd.to_numeric(normalized_df["rating_count"], errors="coerce").fillna(0).astype(int)
    )
    normalized_df["popularity_score"] = (
        pd.to_numeric(normalized_df["popularity_score"], errors="coerce").fillna(0.0)
    )

    normalized_df = normalized_df.sort_values(
        by=["popularity_score", "rating_count", "avg_rating", "movie_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    return normalized_df[
        [
            "movie_id",
            "title",
            "year",
            "genres",
            "genre_list",
            "genre_count",
            "main_genre",
            "link",
            "poster_url",
            "source",
            "in_main_catalog",
            "avg_rating",
            "rating_count",
            "popularity_score",
        ]
    ].copy()


def build_genre_stats(pool_df: pd.DataFrame) -> pd.DataFrame:
    exploded_df = pool_df[["movie_id", "genre_list", "avg_rating", "rating_count", "popularity_score"]].explode(
        "genre_list"
    )
    exploded_df = exploded_df.dropna(subset=["genre_list"]).copy()
    if exploded_df.empty:
        return pd.DataFrame(
            columns=[
                "genre",
                "movie_count",
                "avg_rating",
                "avg_rating_count",
                "avg_popularity_score",
                "sum_popularity_score",
            ]
        )

    genre_stats_df = (
        exploded_df.groupby("genre_list", as_index=False)
        .agg(
            movie_count=("movie_id", "nunique"),
            avg_rating=("avg_rating", "mean"),
            avg_rating_count=("rating_count", "mean"),
            avg_popularity_score=("popularity_score", "mean"),
            sum_popularity_score=("popularity_score", "sum"),
        )
        .rename(columns={"genre_list": "genre"})
        .sort_values(
            by=["sum_popularity_score", "movie_count", "genre"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    return genre_stats_df


def build_movie_link_from_links_row(row: pd.Series) -> str | None:
    imdb_id = row.get("imdbId")
    tmdb_id = row.get("tmdbId")

    if pd.notna(imdb_id):
        try:
            return f"https://www.imdb.com/title/tt{int(imdb_id):07d}"
        except (TypeError, ValueError):
            pass

    if pd.notna(tmdb_id):
        try:
            return f"https://www.themoviedb.org/movie/{int(tmdb_id)}"
        except (TypeError, ValueError):
            pass

    return None


def parse_genres(raw_value: object) -> list[str]:
    if raw_value is None or pd.isna(raw_value):
        return []
    if isinstance(raw_value, list):
        return [str(value).strip() for value in raw_value if str(value).strip()]

    raw_text = str(raw_value).strip()
    if not raw_text:
        return []

    if raw_text.startswith("[") and raw_text.endswith("]"):
        try:
            parsed_value = json.loads(raw_text)
            if isinstance(parsed_value, list):
                return [str(value).strip() for value in parsed_value if str(value).strip()]
        except json.JSONDecodeError:
            pass

    if "|" in raw_text:
        return [value.strip() for value in raw_text.split("|") if value.strip()]
    return [raw_text]


def normalize_genres_value(raw_value: object) -> str:
    genres = parse_genres(raw_value)
    return json.dumps(genres, ensure_ascii=False)


def extract_year(title: str) -> int | None:
    raw_title = str(title).strip()
    if len(raw_title) < 6:
        return None
    if raw_title.endswith(")") and "(" in raw_title:
        candidate = raw_title[-5:-1]
        if candidate.isdigit():
            return int(candidate)
    return None


def write_config(config: dict[str, object]) -> None:
    with CONFIG_OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
