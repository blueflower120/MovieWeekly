from __future__ import annotations

import ast
import math
from pathlib import Path

import pandas as pd

from script.data_preprocess.build_movie_features import (
    attach_rating_stats,
    build_base_movie_features,
)
from script.retrieval_code.retrievers.content import ContentRetriever
from script.retrieval_code.retrievers.itemCF import ItemCFRetriever
from script.retrieval_code.retrievers.popular import PopularRetriever
from script.retrieval_code.retrievers.rule_based import RuleBasedRetriever
from script.retrieval_code.retrievers.userCF import UserCFRetriever


SUPPORTED_SOURCES = ["usercf", "itemcf", "popular", "content", "rule_based"]
DEFAULT_RETRIEVAL_TOPK = 1500


def build_training_feature_table(
    project_root: str | Path | None = None,
    topk: int = DEFAULT_RETRIEVAL_TOPK,
) -> pd.DataFrame:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]

    prerank_dir = root / "data" / "prerank_data"
    train_slices_df = pd.read_csv(prerank_dir / "train_slices.csv")
    train_history_df = pd.read_csv(prerank_dir / "train_history.csv")
    train_history_df = train_history_df.rename(columns={"pseudo_userId": "userId"})

    movie_features_df = build_training_movie_features(root=root, history_df=train_history_df)
    candidate_dfs = build_candidate_dfs(
        history_df=train_history_df,
        user_ids=train_slices_df["pseudo_userId"].astype(int).tolist(),
        movie_features_df=movie_features_df,
        topk=topk,
    )
    return build_feature_table(
        candidate_dfs=candidate_dfs,
        history_df=train_history_df,
        movie_features_df=movie_features_df,
    )


def build_inference_feature_table(
    split: str,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    normalized_split = validate_split(split)
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]

    dataset_dir = root / "data" / "processed" / "dataset"
    movie_features_dir = root / "data" / "processed" / "movie_features"
    retrieval_result_dir = root / "data" / "retrieval_result"

    if normalized_split == "valid":
        history_df = pd.read_csv(dataset_dir / "train.csv")
        movie_features_df = pd.read_csv(movie_features_dir / "train_movie_features.csv")
    else:
        history_df = pd.read_csv(dataset_dir / "test_history.csv")
        movie_features_df = pd.read_csv(movie_features_dir / "test_history_movie_features.csv")

    candidate_dfs = {
        source: pd.read_csv(retrieval_result_dir / f"{normalized_split}_{source}.csv")
        for source in SUPPORTED_SOURCES
    }
    return build_feature_table(
        candidate_dfs=candidate_dfs,
        history_df=history_df,
        movie_features_df=movie_features_df,
    )


def build_training_movie_features(root: Path, history_df: pd.DataFrame) -> pd.DataFrame:
    movies_df = pd.read_csv(root / "data" / "raw" / "movies.csv")
    links_df = pd.read_csv(root / "data" / "raw" / "links.csv")
    base_movie_features_df = build_base_movie_features(movies_df, links_df)
    movie_features_df = attach_rating_stats(base_movie_features_df, history_df)
    movie_features_df = movie_features_df.copy()
    movie_features_df["genre_list"] = movie_features_df["genre_list"].map(str)
    return movie_features_df


def build_candidate_dfs(
    history_df: pd.DataFrame,
    user_ids: list[int],
    movie_features_df: pd.DataFrame,
    topk: int,
) -> dict[str, pd.DataFrame]:
    retrievers = {
        "popular": PopularRetriever(),
        "rule_based": RuleBasedRetriever(),
        "content": ContentRetriever(),
        "itemcf": ItemCFRetriever(),
        "usercf": UserCFRetriever(),
    }

    candidate_dfs: dict[str, pd.DataFrame] = {}
    for source, retriever in retrievers.items():
        retriever.fit(history_df, movie_features_df)
        candidate_dfs[source] = retriever.retrieve(
            user_ids=user_ids,
            history_df=history_df,
            topk=topk,
        )
    return candidate_dfs


def build_feature_table(
    candidate_dfs: dict[str, pd.DataFrame],
    history_df: pd.DataFrame,
    movie_features_df: pd.DataFrame,
) -> pd.DataFrame:
    normalized_candidate_dfs = {
        source: normalize_candidate_df(candidate_dfs[source], source)
        for source in SUPPORTED_SOURCES
    }

    merged_df = merge_candidate_frames(normalized_candidate_dfs)
    if merged_df.empty:
        return merged_df

    enriched_df = add_source_features(merged_df)
    movie_meta_map = build_movie_meta_map(movie_features_df)
    user_pref_map = build_user_pref_map(history_df, movie_meta_map)
    history_stats_map = build_history_stats_map(history_df, movie_meta_map)

    enriched_df = add_preference_features(
        feature_df=enriched_df,
        movie_meta_map=movie_meta_map,
        user_pref_map=user_pref_map,
        history_stats_map=history_stats_map,
        movie_features_df=movie_features_df,
    )
    enriched_df["rule_final_score"] = compute_rule_final_score(enriched_df)
    return enriched_df.sort_values(["userId", "best_rank", "movieId"]).reset_index(drop=True)


def normalize_candidate_df(candidate_df: pd.DataFrame, source: str) -> pd.DataFrame:
    required_columns = {"userId", "movieId", "score", "rank"}
    missing_columns = required_columns.difference(candidate_df.columns)
    if missing_columns:
        raise ValueError(
            f"Candidate DataFrame for {source} missing columns: {sorted(missing_columns)}"
        )

    normalized_df = candidate_df.loc[:, ["userId", "movieId", "score", "rank"]].copy()
    normalized_df["userId"] = normalized_df["userId"].astype(int)
    normalized_df["movieId"] = normalized_df["movieId"].astype(int)
    normalized_df["score"] = normalized_df["score"].astype(float)
    normalized_df["rank"] = normalized_df["rank"].astype(int)
    return normalized_df.rename(
        columns={
            "score": f"{source}_score",
            "rank": f"{source}_rank",
        }
    )


def merge_candidate_frames(candidate_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    merged_df: pd.DataFrame | None = None
    for source in SUPPORTED_SOURCES:
        source_df = candidate_dfs[source]
        merged_df = source_df if merged_df is None else merged_df.merge(
            source_df,
            on=["userId", "movieId"],
            how="outer",
        )

    if merged_df is None:
        return pd.DataFrame()

    score_fill_map = {f"{source}_score": 0.0 for source in SUPPORTED_SOURCES}
    return merged_df.fillna(score_fill_map)


def add_source_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    enriched_df = feature_df.copy()

    for source in SUPPORTED_SOURCES:
        rank_column = f"{source}_rank"
        score_column = f"{source}_score"

        enriched_df[f"{source}_hit"] = enriched_df[rank_column].notna().astype(int)
        enriched_df[f"{source}_rank_filled"] = enriched_df[rank_column].fillna(99999).astype(int)
        enriched_df[f"{source}_score_norm"] = 0.0

        hit_mask = enriched_df[f"{source}_hit"] == 1
        if hit_mask.any():
            normalized_scores = normalize_score_by_user(
                enriched_df.loc[hit_mask, ["userId", score_column]].rename(
                    columns={score_column: "score"}
                )
            )
            enriched_df.loc[hit_mask, f"{source}_score_norm"] = normalized_scores.values

        enriched_df[f"{source}_rank_bonus"] = enriched_df[f"{source}_rank_filled"].map(
            lambda rank_value: 0.0
            if int(rank_value) >= 99999
            else 1.0 / math.log(2.0 + int(rank_value))
        )

    rank_columns = [f"{source}_rank_filled" for source in SUPPORTED_SOURCES]
    enriched_df["multi_hit_count"] = sum(enriched_df[f"{source}_hit"] for source in SUPPORTED_SOURCES)
    enriched_df["multi_hit_bonus"] = enriched_df["multi_hit_count"].map(math.log1p)
    enriched_df["cf_hit_bonus"] = (
        (enriched_df["usercf_hit"] == 1) & (enriched_df["itemcf_hit"] == 1)
    ).astype(int)
    enriched_df["best_rank"] = enriched_df[rank_columns].min(axis=1)
    enriched_df["second_best_rank"] = enriched_df[rank_columns].apply(
        lambda row: second_smallest(row.tolist()),
        axis=1,
    )
    enriched_df["rank_gap"] = enriched_df["second_best_rank"] - enriched_df["best_rank"]
    enriched_df["best_rank_bonus"] = enriched_df["best_rank"].map(
        lambda rank_value: 0.0
        if int(rank_value) >= 99999
        else 1.0 / math.log(2.0 + int(rank_value))
    )
    enriched_df["best_cf_rank_bonus"] = enriched_df[
        ["usercf_rank_filled", "itemcf_rank_filled"]
    ].min(axis=1).map(
        lambda rank_value: 0.0
        if int(rank_value) >= 99999
        else 1.0 / math.log(2.0 + int(rank_value))
    )
    enriched_df["cf_score_product"] = (
        enriched_df["usercf_score_norm"] * enriched_df["itemcf_score_norm"]
    )
    enriched_df["usercf_itemcf_both"] = (
        (enriched_df["usercf_hit"] == 1) & (enriched_df["itemcf_hit"] == 1)
    ).astype(int)
    enriched_df["popular_cf_both"] = (
        (enriched_df["popular_hit"] == 1)
        & ((enriched_df["usercf_hit"] == 1) | (enriched_df["itemcf_hit"] == 1))
    ).astype(int)

    best_source_series = enriched_df.apply(
        lambda row: min(
            (int(row[f"{source}_rank_filled"]), source)
            for source in SUPPORTED_SOURCES
        )[1],
        axis=1,
    )
    for source in SUPPORTED_SOURCES:
        enriched_df[f"best_is_{source}"] = (best_source_series == source).astype(int)

    return enriched_df


def add_preference_features(
    feature_df: pd.DataFrame,
    movie_meta_map: dict[int, dict[str, object]],
    user_pref_map: dict[int, dict[str, object]],
    history_stats_map: dict[int, dict[str, float]],
    movie_features_df: pd.DataFrame,
) -> pd.DataFrame:
    pop_max = float(movie_features_df["rating_count"].fillna(0).max()) if len(movie_features_df) else 1.0
    enriched_df = feature_df.copy()

    recent_interest_match: list[float] = []
    content_match: list[float] = []
    topgenre_hit: list[int] = []
    popularity_bonus: list[float] = []
    recent1_match: list[float] = []
    recent3_max_match: list[float] = []
    recent3_avg_match: list[float] = []
    history_len: list[int] = []
    high_rating_ratio: list[float] = []
    genre_diversity: list[float] = []

    for row in enriched_df.itertuples(index=False):
        user_id = int(row.userId)
        movie_id = int(row.movieId)

        user_pref = user_pref_map.get(
            user_id,
            {"genre_pref": {}, "mean_year": None, "recent_movies": []},
        )
        movie_meta = movie_meta_map.get(
            movie_id,
            {"genres": set(), "year": None, "rating_count": 0},
        )
        genres = movie_meta.get("genres", set())
        genre_pref = user_pref["genre_pref"]

        genre_score = sum(genre_pref.get(genre, 0.0) for genre in genres) if genre_pref else 0.0
        year_score = year_similarity(user_pref["mean_year"], movie_meta.get("year"))
        content_match.append(0.75 * genre_score + 0.25 * year_score)

        top_pref_genres = (
            set(sorted(genre_pref, key=genre_pref.get, reverse=True)[:3]) if genre_pref else set()
        )
        topgenre_hit.append(1 if top_pref_genres and genres.intersection(top_pref_genres) else 0)

        recent_movies = user_pref["recent_movies"]
        if recent_movies:
            similarity_list = [
                0.8 * jaccard_similarity(genres, recent_genres)
                + 0.2 * year_similarity(movie_meta.get("year"), recent_year)
                for recent_genres, recent_year in recent_movies
            ]
            last_three_similarity_list = similarity_list[-3:]
            recent_interest_match.append(max(similarity_list))
            recent1_match.append(similarity_list[-1])
            recent3_max_match.append(max(last_three_similarity_list))
            recent3_avg_match.append(
                sum(last_three_similarity_list) / len(last_three_similarity_list)
            )
        else:
            recent_interest_match.append(0.0)
            recent1_match.append(0.0)
            recent3_max_match.append(0.0)
            recent3_avg_match.append(0.0)

        rating_count = float(movie_meta.get("rating_count", 0) or 0)
        popularity_bonus.append(
            math.log1p(rating_count) / math.log1p(pop_max) if pop_max > 0 else 0.0
        )

        history_stats = history_stats_map.get(
            user_id,
            {"history_len": 0, "high_rating_ratio": 0.0, "genre_diversity": 0.0},
        )
        history_len.append(int(history_stats["history_len"]))
        high_rating_ratio.append(float(history_stats["high_rating_ratio"]))
        genre_diversity.append(float(history_stats["genre_diversity"]))

    enriched_df["recent_interest_match"] = recent_interest_match
    enriched_df["content_match"] = content_match
    enriched_df["topgenre_hit"] = topgenre_hit
    enriched_df["popularity_bonus"] = popularity_bonus
    enriched_df["recent1_match"] = recent1_match
    enriched_df["recent3_max_match"] = recent3_max_match
    enriched_df["recent3_avg_match"] = recent3_avg_match
    enriched_df["history_len"] = history_len
    enriched_df["high_rating_ratio"] = high_rating_ratio
    enriched_df["genre_diversity"] = genre_diversity
    return enriched_df


def build_movie_meta_map(movie_features_df: pd.DataFrame) -> dict[int, dict[str, object]]:
    movie_meta_df = movie_features_df.loc[:, ["movie_id", "genre_list", "year", "rating_count"]].copy()
    movie_meta_df["genres"] = movie_meta_df["genre_list"].map(parse_genres)
    return movie_meta_df.set_index("movie_id").to_dict("index")


def build_user_pref_map(
    history_df: pd.DataFrame,
    movie_meta_map: dict[int, dict[str, object]],
) -> dict[int, dict[str, object]]:
    positive_history_df = history_df[history_df["rating"] >= 4.0].copy()
    positive_history_df = positive_history_df.sort_values(["userId", "timestamp", "movieId"])

    user_pref_map: dict[int, dict[str, object]] = {}
    for user_id, user_history_df in positive_history_df.groupby("userId", sort=False):
        recent_history_df = user_history_df.tail(8).copy()
        genre_weight_map: dict[str, float] = {}
        year_list: list[int] = []
        recent_movie_profiles: list[tuple[set[str], int | None]] = []

        for movie_id, rating in recent_history_df[["movieId", "rating"]].itertuples(
            index=False, name=None
        ):
            movie_meta = movie_meta_map.get(int(movie_id))
            if movie_meta is None:
                continue

            genres = movie_meta.get("genres", set())
            year = movie_meta.get("year")
            recent_movie_profiles.append((genres, year))

            if year is not None and not pd.isna(year):
                year_list.append(int(year))

            if genres:
                weight = float(rating) / 5.0 / len(genres)
                for genre in genres:
                    genre_weight_map[str(genre)] = genre_weight_map.get(str(genre), 0.0) + weight

        total_weight = sum(genre_weight_map.values())
        normalized_genre_weight_map = (
            {genre: value / total_weight for genre, value in genre_weight_map.items()}
            if total_weight > 0
            else {}
        )
        user_pref_map[int(user_id)] = {
            "genre_pref": normalized_genre_weight_map,
            "mean_year": round(sum(year_list) / len(year_list)) if year_list else None,
            "recent_movies": recent_movie_profiles[-5:],
        }

    return user_pref_map


def build_history_stats_map(
    history_df: pd.DataFrame,
    movie_meta_map: dict[int, dict[str, object]],
) -> dict[int, dict[str, float]]:
    history_stats_map: dict[int, dict[str, float]] = {}

    for user_id, user_history_df in history_df.groupby("userId", sort=False):
        history_len = len(user_history_df)
        high_rating_ratio = (
            float((user_history_df["rating"] >= 4.0).mean()) if history_len else 0.0
        )

        genre_counter: dict[str, int] = {}
        genre_total = 0
        for movie_id in user_history_df["movieId"].astype(int).tolist():
            movie_meta = movie_meta_map.get(movie_id)
            if movie_meta is None:
                continue
            for genre in movie_meta.get("genres", set()):
                genre_counter[str(genre)] = genre_counter.get(str(genre), 0) + 1
                genre_total += 1

        genre_diversity = (
            -sum(
                (count / genre_total) * math.log((count / genre_total) + 1e-12)
                for count in genre_counter.values()
            )
            if genre_total
            else 0.0
        )
        history_stats_map[int(user_id)] = {
            "history_len": float(history_len),
            "high_rating_ratio": high_rating_ratio,
            "genre_diversity": genre_diversity,
        }

    return history_stats_map


def normalize_score_by_user(score_df: pd.DataFrame) -> pd.Series:
    normalized_score_series = pd.Series(index=score_df.index, dtype=float)
    for _, index_values in score_df.groupby("userId").groups.items():
        user_score_series = score_df.loc[index_values, "score"].astype(float)
        min_score = float(user_score_series.min())
        max_score = float(user_score_series.max())
        normalized_score_series.loc[index_values] = (
            (user_score_series - min_score) / (max_score - min_score)
            if max_score > min_score
            else 1.0
        )
    return normalized_score_series


def compute_rule_final_score(feature_df: pd.DataFrame) -> pd.Series:
    return (
        3.4 * feature_df["usercf_score_norm"]
        + 3.0 * feature_df["itemcf_score_norm"]
        + 0.3 * feature_df["popular_score_norm"]
        + 0.2 * feature_df["content_score_norm"]
        + 0.03 * feature_df["rule_based_score_norm"]
        + 1.2 * feature_df["usercf_rank_bonus"]
        + 1.2 * feature_df["itemcf_rank_bonus"]
        + 1.5 * feature_df["multi_hit_bonus"]
        + 1.8 * feature_df["best_cf_rank_bonus"]
        + 1.2 * feature_df["cf_hit_bonus"]
        + 1.2 * feature_df["recent_interest_match"]
        + 0.35 * feature_df["content_match"]
        + 0.2 * feature_df["popularity_bonus"]
        + 0.5 * feature_df["topgenre_hit"]
    )


def parse_genres(raw_genre_list: object) -> set[str]:
    if pd.isna(raw_genre_list):
        return set()

    if isinstance(raw_genre_list, list):
        return {str(genre) for genre in raw_genre_list if str(genre)}

    try:
        parsed = ast.literal_eval(str(raw_genre_list))
    except (ValueError, SyntaxError):
        return set()

    if not isinstance(parsed, list):
        return set()
    return {str(genre) for genre in parsed if str(genre)}


def jaccard_similarity(left_genres: set[str], right_genres: set[str]) -> float:
    if not left_genres or not right_genres:
        return 0.0
    return len(left_genres & right_genres) / len(left_genres | right_genres)


def year_similarity(left_year: int | None, right_year: int | None) -> float:
    if left_year is None or right_year is None or pd.isna(left_year) or pd.isna(right_year):
        return 0.0
    return 1.0 / (1.0 + abs(int(left_year) - int(right_year)) / 5.0)


def second_smallest(values: list[int]) -> int:
    sorted_values = sorted(values)
    return sorted_values[1] if len(sorted_values) > 1 else sorted_values[0]


def validate_split(split: str) -> str:
    normalized_split = split.strip().lower()
    if normalized_split not in {"valid", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    return normalized_split
