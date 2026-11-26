from pathlib import Path

import pandas as pd

from synthetic_rec_eval.evaluation.prime_pantry_r0_lock import (
    validate_prime_pantry_r0_lock,
)


def test_r0_lock_accepts_complete_sealed_validation_artifacts(tmp_path: Path):
    names = {
        "cohort_summary.csv", "r0_checks.csv", "r0_summary.json",
        "training_positive_catalog.parquet",
        "training_positive_user_cohorts.parquet", "validation_queries.parquet",
    }
    for name in names:
        (tmp_path / name).write_bytes(name.encode())

    def digest(path: Path) -> str:
        return f"hash:{path.name}"

    manifest = {
        "status": "PASS",
        "phase": "B2C_R0_VALIDATION_ONLY",
        "test_status": "SEALED_NOT_ANALYZED",
        "raw_source_loaded_as_single_file": True,
        "test_window_available_at_ingestion_boundary": True,
        "test_events_passed_to_analytical_code": False,
        "test_queries_built": False,
        "test_metrics_computed": False,
        "protocol": {
            "positive_rating_threshold": 4.0,
            "primary_preprocessing": "raw",
        },
        "outputs": {name: {"sha256": f"hash:{name}"} for name in names},
    }
    summary = {
        "validation_queries": 100,
        "validation_evaluable_users": 90,
        "validation_target_catalog_coverage": 0.95,
        "test_status": "SEALED_NOT_ANALYZED",
    }
    checks = pd.DataFrame([{"check": "sealed", "status": "PASS"}])
    result = validate_prime_pantry_r0_lock(
        manifest, summary, checks, tmp_path, digest
    )
    assert (result.status == "PASS").all()


def test_r0_lock_rejects_test_metrics_and_hash_drift(tmp_path: Path):
    manifest = {
        "status": "PASS",
        "phase": "B2C_R0_VALIDATION_ONLY",
        "test_status": "SEALED_NOT_ANALYZED",
        "raw_source_loaded_as_single_file": True,
        "test_window_available_at_ingestion_boundary": True,
        "test_events_passed_to_analytical_code": False,
        "test_queries_built": False,
        "test_metrics_computed": True,
        "protocol": {
            "positive_rating_threshold": 4.0,
            "primary_preprocessing": "raw",
        },
        "outputs": {},
    }
    summary = {
        "validation_queries": 10,
        "validation_evaluable_users": 10,
        "validation_target_catalog_coverage": 1.0,
        "test_status": "SEALED_NOT_ANALYZED",
    }
    checks = pd.DataFrame([{"check": "sealed", "status": "PASS"}])
    result = validate_prime_pantry_r0_lock(
        manifest, summary, checks, tmp_path, lambda path: "actual"
    )
    failed = set(result.loc[result.status == "FAIL", "check"])
    assert "test_metrics_absent" in failed
    assert "required_outputs_registered" in failed
