from __future__ import annotations

import json
import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"
MODEL_REGISTRY_DIR = PROJECT_ROOT / "data" / "model_registry"
ACTIVE_MODELS_PATH = MODEL_REGISTRY_DIR / "active_models.json"
VALID_STAGES = {"prerank", "rank", "rerank"}


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def register_model(
    stage: str,
    model_name: str,
    model_version: str,
    model_path: str,
    is_active: bool = False,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    normalized_stage = normalize_stage(stage)
    normalized_model_name = normalize_text(model_name, "model_name")
    normalized_model_version = normalize_text(model_version, "model_version")
    normalized_model_path = normalize_text(model_path, "model_path")

    with get_connection(db_path) as connection:
        if is_active:
            connection.execute(
                """
                UPDATE model_registry
                SET is_active = 0
                WHERE stage = ?
                """,
                (normalized_stage,),
            )

        cursor = connection.execute(
            """
            INSERT INTO model_registry (
                stage, model_name, model_version, model_path, is_active
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                normalized_stage,
                normalized_model_name,
                normalized_model_version,
                normalized_model_path,
                1 if is_active else 0,
            ),
        )
        registry_id = int(cursor.lastrowid)
        connection.commit()

    registered_model = get_registry_record(registry_id=registry_id, db_path=db_path)
    if registered_model is None:
        raise RuntimeError("Failed to register model.")

    if is_active:
        sync_active_models_file(db_path=db_path)
    return registered_model


def activate_model(
    stage: str,
    model_version: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object]:
    normalized_stage = normalize_stage(stage)
    normalized_model_version = normalize_text(model_version, "model_version")

    with get_connection(db_path) as connection:
        existing_row = connection.execute(
            """
            SELECT registry_id
            FROM model_registry
            WHERE stage = ?
              AND model_version = ?
            ORDER BY registry_id DESC
            LIMIT 1
            """,
            (normalized_stage, normalized_model_version),
        ).fetchone()
        if existing_row is None:
            raise ValueError(
                f"Model not found for stage={normalized_stage}, version={normalized_model_version}"
            )

        connection.execute(
            """
            UPDATE model_registry
            SET is_active = 0
            WHERE stage = ?
            """,
            (normalized_stage,),
        )
        connection.execute(
            """
            UPDATE model_registry
            SET is_active = 1
            WHERE registry_id = ?
            """,
            (int(existing_row["registry_id"]),),
        )
        connection.commit()

    sync_active_models_file(db_path=db_path)
    active_model = get_active_model(stage=normalized_stage, db_path=db_path)
    if active_model is None:
        raise RuntimeError("Failed to activate model.")
    return active_model


def get_active_model(
    stage: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object] | None:
    normalized_stage = normalize_stage(stage)
    with get_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT
                registry_id,
                stage,
                model_name,
                model_version,
                model_path,
                is_active,
                created_at
            FROM model_registry
            WHERE stage = ?
              AND is_active = 1
            ORDER BY registry_id DESC
            LIMIT 1
            """,
            (normalized_stage,),
        ).fetchone()
    return None if row is None else dict(row)


def list_registered_models(
    stage: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    query = """
        SELECT
            registry_id,
            stage,
            model_name,
            model_version,
            model_path,
            is_active,
            created_at
        FROM model_registry
        WHERE 1 = 1
    """
    parameters: list[object] = []
    if stage is not None:
        query += " AND stage = ?"
        parameters.append(normalize_stage(stage))
    query += " ORDER BY stage ASC, is_active DESC, registry_id DESC"

    with get_connection(db_path) as connection:
        rows = connection.execute(query, tuple(parameters)).fetchall()
    return [dict(row) for row in rows]


def sync_active_models_file(
    db_path: str | Path = DEFAULT_DB_PATH,
    output_path: str | Path = ACTIVE_MODELS_PATH,
) -> Path:
    payload: dict[str, dict[str, object]] = {}
    for stage in sorted(VALID_STAGES):
        active_model = get_active_model(stage=stage, db_path=db_path)
        if active_model is None:
            continue
        payload[stage] = {
            "model_name": active_model["model_name"],
            "model_version": active_model["model_version"],
            "model_path": active_model["model_path"],
            "registry_id": active_model["registry_id"],
            "created_at": active_model["created_at"],
        }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_file


def load_active_models_config(
    config_path: str | Path = ACTIVE_MODELS_PATH,
) -> dict[str, dict[str, object]]:
    path = Path(config_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def get_registry_record(
    registry_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object] | None:
    with get_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT
                registry_id,
                stage,
                model_name,
                model_version,
                model_path,
                is_active,
                created_at
            FROM model_registry
            WHERE registry_id = ?
            """,
            (int(registry_id),),
        ).fetchone()
    return None if row is None else dict(row)


def normalize_stage(stage: str) -> str:
    normalized_stage = str(stage).strip().lower()
    if normalized_stage not in VALID_STAGES:
        raise ValueError(f"Unsupported stage: {stage}")
    return normalized_stage


def normalize_text(value: str, field_name: str) -> str:
    normalized_value = str(value).strip()
    if not normalized_value:
        raise ValueError(f"{field_name} cannot be empty.")
    return normalized_value

