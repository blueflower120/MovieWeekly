from __future__ import annotations

from pathlib import Path

import pandas as pd


SUPPORTED_SPLITS = {"valid", "test"}
SUPPORTED_SOURCES = ["usercf", "itemcf", "popular", "content", "rule_based", "fusion"]


def get_project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]


def get_prerank_data_dir(project_root: str | Path | None = None) -> Path:
    return get_project_root(project_root) / "data" / "prerank_data"


def get_model_dir(project_root: str | Path | None = None) -> Path:
    return get_prerank_data_dir(project_root) / "model"


def get_artifacts_dir(project_root: str | Path | None = None) -> Path:
    return get_prerank_data_dir(project_root) / "artifacts"


def ensure_prerank_dirs(project_root: str | Path | None = None) -> dict[str, Path]:
    prerank_data_dir = get_prerank_data_dir(project_root)
    model_dir = get_model_dir(project_root)
    artifacts_dir = get_artifacts_dir(project_root)

    for directory in [prerank_data_dir, model_dir, artifacts_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    return {
        "prerank_data_dir": prerank_data_dir,
        "model_dir": model_dir,
        "artifacts_dir": artifacts_dir,
    }


def load_raw_ratings(project_root: str | Path | None = None) -> pd.DataFrame:
    root = get_project_root(project_root)
    return pd.read_csv(root / "data" / "raw" / "ratings.csv")


def load_raw_movies(project_root: str | Path | None = None) -> pd.DataFrame:
    root = get_project_root(project_root)
    return pd.read_csv(root / "data" / "raw" / "movies.csv")


def load_raw_links(project_root: str | Path | None = None) -> pd.DataFrame:
    root = get_project_root(project_root)
    return pd.read_csv(root / "data" / "raw" / "links.csv")


def load_train_slices(project_root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(get_prerank_data_dir(project_root) / "train_slices.csv")


def load_train_history(project_root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(get_prerank_data_dir(project_root) / "train_history.csv")


def load_train_future_labels(project_root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(get_prerank_data_dir(project_root) / "train_future_labels.csv")


def load_train_samples(project_root: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(get_prerank_data_dir(project_root) / "train_samples.csv")


def save_train_samples(
    train_samples_df: pd.DataFrame,
    project_root: str | Path | None = None,
) -> Path:
    output_path = get_prerank_data_dir(project_root) / "train_samples.csv"
    train_samples_df.to_csv(output_path, index=False)
    return output_path


def validate_split(split: str) -> str:
    normalized_split = split.strip().lower()
    if normalized_split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split: {split}")
    return normalized_split


def validate_source(source: str) -> str:
    normalized_source = source.strip().lower()
    if normalized_source not in SUPPORTED_SOURCES:
        raise ValueError(f"Unsupported source: {source}")
    return normalized_source


def load_processed_history(
    split: str,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    normalized_split = validate_split(split)
    root = get_project_root(project_root)
    dataset_dir = root / "data" / "processed" / "dataset"

    if normalized_split == "valid":
        return pd.read_csv(dataset_dir / "train.csv")
    return pd.read_csv(dataset_dir / "test_history.csv")


def load_processed_target(
    split: str,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    normalized_split = validate_split(split)
    root = get_project_root(project_root)
    dataset_dir = root / "data" / "processed" / "dataset"

    if normalized_split == "valid":
        target_df = pd.read_csv(dataset_dir / "valid.csv")
    else:
        target_df = pd.read_csv(dataset_dir / "test.csv")

    return target_df.loc[:, ["userId", "movieId"]].drop_duplicates().copy()


def load_processed_movie_features(
    split: str,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    normalized_split = validate_split(split)
    root = get_project_root(project_root)
    movie_features_dir = root / "data" / "processed" / "movie_features"

    if normalized_split == "valid":
        return pd.read_csv(movie_features_dir / "train_movie_features.csv")
    return pd.read_csv(movie_features_dir / "test_history_movie_features.csv")


def load_retrieval_result(
    split: str,
    source: str,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    normalized_split = validate_split(split)
    normalized_source = validate_source(source)
    root = get_project_root(project_root)
    retrieval_result_dir = root / "data" / "retrieval_result"
    return pd.read_csv(retrieval_result_dir / f"{normalized_split}_{normalized_source}.csv")


def load_retrieval_results(
    split: str,
    sources: list[str] | None = None,
    project_root: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    normalized_split = validate_split(split)
    selected_sources = sources if sources is not None else SUPPORTED_SOURCES
    return {
        validate_source(source): load_retrieval_result(
            split=normalized_split,
            source=source,
            project_root=project_root,
        )
        for source in selected_sources
    }


def save_prerank_result(
    result_df: pd.DataFrame,
    split: str,
    project_root: str | Path | None = None,
) -> Path:
    normalized_split = validate_split(split)
    output_path = get_prerank_data_dir(project_root) / f"{normalized_split}_prerank.csv"
    result_df.to_csv(output_path, index=False)
    return output_path


def get_model_path(
    project_root: str | Path | None = None,
    model_name: str = "lgbm_prerank",
) -> Path:
    return get_model_dir(project_root) / f"{model_name}.txt"


def get_feature_columns_path(project_root: str | Path | None = None) -> Path:
    return get_model_dir(project_root) / "feature_columns.json"


def get_feature_importance_path(project_root: str | Path | None = None) -> Path:
    return get_artifacts_dir(project_root) / "feature_importance.csv"


def get_train_config_path(project_root: str | Path | None = None) -> Path:
    return get_artifacts_dir(project_root) / "train_config.json"


def get_valid_metrics_path(project_root: str | Path | None = None) -> Path:
    return get_artifacts_dir(project_root) / "valid_metrics.json"


def get_test_metrics_path(project_root: str | Path | None = None) -> Path:
    return get_artifacts_dir(project_root) / "test_metrics.json"
