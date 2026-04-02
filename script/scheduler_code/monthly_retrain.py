from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVICE_DATA_DIR = PROJECT_ROOT / "data" / "service_data"
MONTHLY_RETRAIN_LOG_PATH = SERVICE_DATA_DIR / "monthly_retrain_log.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run monthly retraining pipeline for MovieWeekly.")
    parser.add_argument(
        "--retrain-version",
        type=str,
        required=True,
        help="Model version label, e.g. 2026-04.",
    )
    parser.add_argument(
        "--skip-prerank",
        action="store_true",
        help="Skip prerank model retraining.",
    )
    parser.add_argument(
        "--skip-rank",
        action="store_true",
        help="Skip rank model retraining.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_monthly_retrain(
        retrain_version=args.retrain_version,
        run_prerank=not args.skip_prerank,
        run_rank=not args.skip_rank,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def run_monthly_retrain(
    retrain_version: str,
    run_prerank: bool = True,
    run_rank: bool = True,
    project_root: str | Path | None = None,
) -> dict[str, object]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    SERVICE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    step_results: list[dict[str, object]] = []

    if run_prerank:
        step_results.append(
            run_python_step(
                root=root,
                step_name="train_prerank",
                command=[sys.executable, "script/prerank_code/run_train_prerank.py"],
            )
        )

    if run_rank:
        step_results.append(
            run_python_step(
                root=root,
                step_name="train_rank",
                command=[sys.executable, "script/rank_code/train_ranker.py"],
            )
        )

    success = all(step_result["success"] for step_result in step_results) if step_results else True
    result = {
        "retrain_version": str(retrain_version),
        "success": bool(success),
        "run_prerank": bool(run_prerank),
        "run_rank": bool(run_rank),
        "step_results": step_results,
    }
    MONTHLY_RETRAIN_LOG_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def run_python_step(
    root: Path,
    step_name: str,
    command: list[str],
) -> dict[str, object]:
    completed = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
    )
    return {
        "step_name": str(step_name),
        "success": completed.returncode == 0,
        "returncode": int(completed.returncode),
        "command": command,
        "stdout_tail": tail_text(completed.stdout),
        "stderr_tail": tail_text(completed.stderr),
    }


def tail_text(raw_text: str, max_lines: int = 20) -> list[str]:
    lines = [line for line in str(raw_text).splitlines() if line.strip()]
    if len(lines) <= max_lines:
        return lines
    return lines[-max_lines:]


if __name__ == "__main__":
    main()
