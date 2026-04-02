import re
import pandas as pd

title_year_pattern = re.compile(r"^(?P<title>.*?)(?:\s+\((?P<year>\d{4})\))?$")


def split_title_and_year(raw_title: str) -> tuple[str, object]:
    match = title_year_pattern.match(raw_title.strip())
    if not match:
        return raw_title.strip(), pd.NA
    title = match.group("title").strip()
    year = match.group("year")
    return title, int(year) if year else pd.NA


def parse_genres(genres: str) -> list[str]:
    if pd.isna(genres) or genres == "(no genres listed)":
        return []
    return genres.split("|")


def build_base_movie_features(movies: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    title_parts = movies["title"].apply(split_title_and_year)

    base = movies.copy()
    base["title"] = title_parts.apply(lambda item: item[0])
    base["year"] = title_parts.apply(lambda item: item[1])
    base["genre_list"] = base["genres"].apply(parse_genres)
    base = base.rename(columns={"movieId": "movie_id"})
    base = base.merge(
        links[["movieId", "imdbId"]].rename(columns={"movieId": "movie_id"}),
        on="movie_id",
        how="left",
    )

    return base[["movie_id", "title", "year", "genre_list", "imdbId"]]


def attach_rating_stats(base: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    stats = (
        ratings.groupby("movieId")["rating"]
        .agg(rating_count="count", avg_rating="mean")
        .reset_index()
        .rename(columns={"movieId": "movie_id"})
    )
    features = base.merge(stats, on="movie_id", how="left")
    features["rating_count"] = features["rating_count"].fillna(0).astype(int)
    features["avg_rating"] = features["avg_rating"].round(4)
    return features


def main() -> None:
    movies = pd.read_csv("../../data/raw/movies.csv")
    links = pd.read_csv("../../data/raw/links.csv")
    train = pd.read_csv("../../data/processed/dataset/train.csv")
    test_history = pd.read_csv("../../data/processed/dataset/test_history.csv")

    base_features = build_base_movie_features(movies, links)
    train_features = attach_rating_stats(base_features, train)
    test_history_features = attach_rating_stats(base_features, test_history)

    train_features.to_csv("../../data/processed/movie_features/train_movie_features.csv", index=False)
    test_history_features.to_csv(
        "../../data/processed/movie_features/test_history_movie_features.csv", index=False
    )

    print(f"train_movie_features: {len(train_features)} rows")
    print(f"test_history_movie_features: {len(test_history_features)} rows")


if __name__ == "__main__":
    main()
