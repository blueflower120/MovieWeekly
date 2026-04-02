from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd


NON_FEATURE_COLUMNS = {
    "userId",
    "movieId",
    "label",
    "sample_weight",
    "target_movie",
    "future_positive",
    "future_low",
}

DEFAULT_MODEL_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 30,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_estimators": 400,
    "random_state": 2024,
    "n_jobs": -1,
}


def get_feature_columns(train_df: pd.DataFrame) -> list[str]:
    feature_columns = [
        column
        for column in train_df.columns
        if column not in NON_FEATURE_COLUMNS
    ]
    return sorted(feature_columns)


def build_model(model_params: dict | None = None) -> lgb.LGBMClassifier:
    merged_params = DEFAULT_MODEL_PARAMS.copy()
    if model_params:
        merged_params.update(model_params)
    return lgb.LGBMClassifier(**merged_params)


def train_prerank_model(
    train_df: pd.DataFrame,
    model_params: dict | None = None,
) -> tuple[lgb.LGBMClassifier, list[str]]:
    required_columns = {"label", "sample_weight"}
    missing_columns = required_columns.difference(train_df.columns)
    if missing_columns:
        raise ValueError(f"Training DataFrame missing columns: {sorted(missing_columns)}")

    feature_columns = get_feature_columns(train_df)
    if not feature_columns:
        raise ValueError("No feature columns found for training.")

    model = build_model(model_params=model_params)
    model.fit(
        train_df[feature_columns],
        train_df["label"].astype(int),
        sample_weight=train_df["sample_weight"].astype(float),
    )
    return model, feature_columns


def predict_scores(
    model: lgb.LGBMClassifier,
    feature_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.Series:
    missing_columns = [column for column in feature_columns if column not in feature_df.columns]
    if missing_columns:
        raise ValueError(f"Prediction DataFrame missing columns: {missing_columns}")

    score_array = model.predict_proba(feature_df[feature_columns])[:, 1]
    return pd.Series(score_array, index=feature_df.index, name="score")


def save_model_artifacts(
    model: lgb.LGBMClassifier,
    feature_columns: list[str],
    output_dir: str | Path,
    model_name: str = "lgbm_prerank",
) -> tuple[Path, Path]:
    model_dir = Path(output_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{model_name}.txt"
    feature_columns_path = model_dir / "feature_columns.json"

    booster = model.booster_
    booster.save_model(str(model_path))

    with feature_columns_path.open("w", encoding="utf-8") as file:
        json.dump(feature_columns, file, ensure_ascii=False, indent=2)

    return model_path, feature_columns_path


def load_model_artifacts(
    output_dir: str | Path,
    model_name: str = "lgbm_prerank",
) -> tuple[lgb.Booster, list[str]]:
    model_dir = Path(output_dir)
    model_path = model_dir / f"{model_name}.txt"
    feature_columns_path = model_dir / "feature_columns.json"

    booster = lgb.Booster(model_file=str(model_path))
    with feature_columns_path.open("r", encoding="utf-8") as file:
        feature_columns = json.load(file)

    return booster, feature_columns


def predict_scores_with_booster(
    booster: lgb.Booster,
    feature_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.Series:
    missing_columns = [column for column in feature_columns if column not in feature_df.columns]
    if missing_columns:
        raise ValueError(f"Prediction DataFrame missing columns: {missing_columns}")

    score_array = booster.predict(feature_df[feature_columns])
    return pd.Series(score_array, index=feature_df.index, name="score")


def build_ranked_result(
    feature_df: pd.DataFrame,
    score_series: pd.Series,
) -> pd.DataFrame:
    ranked_df = feature_df.loc[:, ["userId", "movieId"]].copy()
    ranked_df["score"] = score_series.astype(float)
    ranked_df = ranked_df.sort_values(["userId", "score", "movieId"], ascending=[True, False, True])
    ranked_df["rank"] = ranked_df.groupby("userId").cumcount() + 1
    return ranked_df.reset_index(drop=True)


def export_feature_importance(
    model: lgb.LGBMClassifier,
    feature_columns: list[str],
) -> pd.DataFrame:
    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.feature_importances_,
        }
    )
    return importance_df.sort_values("importance", ascending=False).reset_index(drop=True)
