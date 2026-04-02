from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.prerank_code.data_loader import (
    ensure_prerank_dirs,
    get_feature_importance_path,
    get_train_config_path,
    load_train_samples,
)
from script.prerank_code.model import (
    export_feature_importance,
    save_model_artifacts,
    train_prerank_model,
)
from script.prerank_code.utils import save_dataframe, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGBM prerank model.")
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root path. Defaults to repo root.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="lgbm_prerank",
        help="Saved model name prefix.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_prerank(project_root=args.project_root, model_name=args.model_name)


def train_prerank(
    project_root: str | None = None,
    model_name: str = "lgbm_prerank",
) -> None:
    path_map = ensure_prerank_dirs(project_root)
    train_samples_df = load_train_samples(project_root)

    model, feature_columns = train_prerank_model(train_samples_df)
    model_path, feature_columns_path = save_model_artifacts(
        model=model,
        feature_columns=feature_columns,
        output_dir=path_map["model_dir"],
        model_name=model_name,
    )

    feature_importance_df = export_feature_importance(model, feature_columns)
    feature_importance_path = save_dataframe(
        feature_importance_df,
        get_feature_importance_path(project_root),
    )

    train_config = {
        "train_rows": int(len(train_samples_df)),
        "positive_rows": int((train_samples_df["label"] == 1).sum()),
        "negative_rows": int((train_samples_df["label"] == 0).sum()),
        "feature_count": int(len(feature_columns)),
        "model_name": model_name,
        "model_path": str(model_path),
        "feature_columns_path": str(feature_columns_path),
        "feature_importance_path": str(feature_importance_path),
    }
    train_config_path = write_json(train_config, get_train_config_path(project_root))

    print(f"train_rows: {train_config['train_rows']}")
    print(f"positive_rows: {train_config['positive_rows']}")
    print(f"negative_rows: {train_config['negative_rows']}")
    print(f"feature_count: {train_config['feature_count']}")
    print(f"model_path: {model_path}")
    print(f"feature_columns_path: {feature_columns_path}")
    print(f"feature_importance_path: {feature_importance_path}")
    print(f"train_config_path: {train_config_path}")


if __name__ == "__main__":
    main()
