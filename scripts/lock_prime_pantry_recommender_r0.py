from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.evaluation.prime_pantry_r0_lock import (
    validate_prime_pantry_r0_lock,
)
from synthetic_rec_eval.generators.common import file_sha256


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def run(r0_dir: Path, output_dir: Path) -> None:
    manifest_path = r0_dir / "r0_manifest.json"
    summary_path = r0_dir / "r0_summary.json"
    checks_path = r0_dir / "r0_checks.csv"
    for path in (manifest_path, summary_path, checks_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required R0 artifact not found: {path}")

    manifest = load_json(manifest_path)
    summary = load_json(summary_path)
    checks = pd.read_csv(checks_path)
    lock_checks = validate_prime_pantry_r0_lock(
        manifest, summary, checks, r0_dir, file_sha256
    )
    failures = lock_checks[lock_checks.status != "PASS"]
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_checks.to_csv(output_dir / "r0_lock_checks.csv", index=False)

    decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_R0_LOCK",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "r0_dir": str(r0_dir),
        "r0_manifest_sha256": file_sha256(manifest_path),
        "r0_summary_sha256": file_sha256(summary_path),
        "r0_checks_sha256": file_sha256(checks_path),
        "protocol_config_path": manifest["config_path"],
        "protocol_config_sha256": manifest["config_sha256"],
        "validation_queries": summary["validation_queries"],
        "validation_evaluable_users": summary["validation_evaluable_users"],
        "validation_target_catalog_coverage": summary[
            "validation_target_catalog_coverage"
        ],
        "positive_rating_threshold": summary["positive_rating_threshold"],
        "test_status": manifest["test_status"],
        "test_events_passed_to_analytical_code": manifest[
            "test_events_passed_to_analytical_code"
        ],
        "test_queries_built": manifest["test_queries_built"],
        "test_metrics_computed": manifest["test_metrics_computed"],
        "r1_validation_execution_authorized": failures.empty,
        "failed_checks": failures.check.tolist(),
    }
    decision_path = output_dir / "r0_lock_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    if not failures.empty:
        raise RuntimeError(
            f"Prime Pantry R0 lock failed: {failures.check.tolist()}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lock Prime Pantry B2C-R0 artifacts before recommender selection."
    )
    parser.add_argument(
        "--r0-dir", type=Path,
        default=Path("results/recommenders/prime_pantry/v1/r0"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/recommenders/prime_pantry/v1/r0_lock"),
    )
    args = parser.parse_args()
    run(args.r0_dir, args.output_dir)


if __name__ == "__main__":
    main()
