from __future__ import annotations

import argparse
import json
from pathlib import Path

from script.service_code.model_registry_service import (
    activate_model,
    register_model,
    sync_active_models_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVICE_DATA_DIR = PROJECT_ROOT / "data" / "service_data"
MODEL_REGISTRY_REFRESH_LOG_PATH = SERVICE_DATA_DIR / "model_registry_refresh_log.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh active model registry for MovieWeekly.")
    parser.add_argument(
        "--retrain-version",
        type=str,
        required=True,
        help="Model version label, e.g. 2026-04.",
    )
    parser.add_argument(
        "--skip-prerank",
        action="store_true",
        help="Skip prerank model registry refresh.",
    )
    parser.add_argument(
        "--skip-rank",
        action="store_true",
        help="Skip rank model registry refresh.",
    )
    parser.add_argument(
        "--skip-rerank",
        action="store_true",
        help="Skip rerank config registry refresh.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = refresh_model_registry(
        retrain_version=args.retrain_version,
        refresh_prerank=not args.skip_prerank,
        refresh_rank=not args.skip_rank,
        refresh_rerank=not args.skip_rerank,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def refresh_model_registry(
    retrain_version: str,
    refresh_prerank: bool = True,
    refresh_rank: bool = True,
    refresh_rerank: bool = True,
    project_root: str | Path | None = None,
) -> dict[str, object]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    SERVICE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    step_results: list[dict[str, object]] = []

    if refresh_prerank:
        step_results.append(
            register_and_activate_stage(
                stage="prerank",
                model_name="lgbm_prerank",
                model_version=retrain_version,
                model_path=str(root / "data" / "prerank_data" / "model" / "lgbm_prerank.txt"),
            )
        )

    if refresh_rank:
        step_results.append(
            register_and_activate_stage(
                stage="rank",
                model_name="din_ranker",
                model_version=retrain_version,
                model_path=str(root / "data" / "rank_data" / "model" / "din_ranker.pt"),
            )
        )

    if refresh_rerank:
        step_results.append(
            register_and_activate_stage(
                stage="rerank",
                model_name="mmr_rule_rerank",
                model_version=retrain_version,
                model_path=str(root / "data" / "rerank_data" / "artifacts" / "test_rerank_metrics.json"),
            )
        )

    active_models_path = sync_active_models_file()
    result = {
        "retrain_version": str(retrain_version),
        "refresh_prerank": bool(refresh_prerank),
        "refresh_rank": bool(refresh_rank),
        "refresh_rerank": bool(refresh_rerank),
        "step_results": step_results,
        "active_models_path": str(active_models_path),
    }
    MODEL_REGISTRY_REFRESH_LOG_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def register_and_activate_stage(
    stage: str,
    model_name: str,
    model_version: str,
    model_path: str,
) -> dict[str, object]:
    registered_record = register_model(
        stage=stage,
        model_name=model_name,
        model_version=model_version,
        model_path=model_path,
        is_active=False,
    )
    active_record = activate_model(
        stage=stage,
        model_version=model_version,
    )
    return {
        "stage": str(stage),
        "registered_record": registered_record,
        "active_record": active_record,
    }


if __name__ == "__main__":
    main()
