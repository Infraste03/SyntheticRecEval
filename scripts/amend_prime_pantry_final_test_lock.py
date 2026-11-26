from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lock-dir",
        type=Path,
        default=Path("results/recommenders/prime_pantry/v1/pretest_lock"),
    )
    parser.add_argument(
        "--failed-log",
        type=Path,
        default=Path("results/recommenders/prime_pantry/v1/final_test/final_test_console.log"),
    )
    args = parser.parse_args()
    decision_path = args.lock_dir / "pretest_lock_decision.json"
    original_path = args.lock_dir / "pretest_lock_decision_before_amendment_001.json"
    if original_path.exists():
        raise RuntimeError("Amendment 001 has already been applied")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    log_text = args.failed_log.read_text(encoding="utf-8")
    required_failure = "Final-test input is empty or extends beyond test_end"
    if required_failure not in log_text:
        raise RuntimeError("Failed log does not contain the registered boundary error")
    output_dir = args.failed_log.parent
    forbidden = [
        output_dir / "test_queries.parquet",
        output_dir / "query_metrics.parquet",
        output_dir / "condition_metrics.csv",
        output_dir / "final_test_manifest.json",
    ]
    materialized = [str(path) for path in forbidden if path.exists()]
    if materialized:
        raise RuntimeError(f"Retry forbidden because test outputs exist: {materialized}")
    archived_log = output_dir / "final_test_console_attempt_001_failed.log"
    if archived_log.exists():
        raise RuntimeError("Failed attempt log has already been archived")
    archived_log.write_bytes(args.failed_log.read_bytes())

    original_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    changed = [
        "src/synthetic_rec_eval/evaluation/prime_pantry_final_test_protocol.py",
        "tests/test_prime_pantry_final_test_protocol.py",
    ]
    amendment_script = "scripts/amend_prime_pantry_final_test_lock.py"
    for relative in [*changed, amendment_script]:
        path = Path(relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        decision["locked_sources"][relative] = sha256(path)
    decision.update({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization_kind": "AUDITED_SINGLE_RETRY_AFTER_PRE_MATERIALIZATION_FAILURE",
        "test_status_before_retry": "OPENED_FAILED_BEFORE_QUERY_MATERIALIZATION",
        "prior_failed_console_log_sha256": sha256(args.failed_log),
        "amendment_id": "B2C_FINAL_TEST_AMENDMENT_001",
        "amendment_reason": "raw ingestion contains rows after registered test_end; enforce analytical boundary before query construction",
        "changed_locked_sources": changed,
        "test_events_materialized": False,
        "test_queries_built": False,
        "test_metrics_computed": False,
        "final_test_execution_authorized": True,
    })
    amendment = {
        "status": "PASS",
        "amendment_id": decision["amendment_id"],
        "created_utc": decision["created_utc"],
        "original_lock_sha256": sha256(original_path),
        "failed_console_log_sha256": decision["prior_failed_console_log_sha256"],
        "archived_failed_log": str(archived_log),
        "failure_stage": "after_raw_ingestion_before_query_materialization",
        "test_outputs_materialized": False,
        "reason": decision["amendment_reason"],
        "changed_locked_sources": {
            relative: decision["locked_sources"][relative] for relative in changed
        },
        "single_retry_authorized": True,
    }
    (args.lock_dir / "amendment_001.json").write_text(
        json.dumps(amendment, indent=2), encoding="utf-8"
    )
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(amendment, indent=2))


if __name__ == "__main__":
    main()
