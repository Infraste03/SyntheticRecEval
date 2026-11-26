from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd


def validate_prime_pantry_r0_lock(
    manifest: dict[str, Any],
    summary: dict[str, Any],
    checks: pd.DataFrame,
    r0_dir: Path,
    sha256: Callable[[Path], str],
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        rows.append({
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "detail": detail,
        })

    add("r0_manifest_pass", manifest.get("status") == "PASS",
        f"status={manifest.get('status')}")
    add("r0_phase_validation_only",
        manifest.get("phase") == "B2C_R0_VALIDATION_ONLY",
        f"phase={manifest.get('phase')}")
    add("test_status_honest",
        manifest.get("test_status") == "SEALED_NOT_ANALYZED",
        f"test_status={manifest.get('test_status')}")
    add("raw_ingestion_disclosed",
        manifest.get("raw_source_loaded_as_single_file") is True
        and manifest.get("test_window_available_at_ingestion_boundary") is True,
        "full raw ingestion must remain explicit")
    add("test_excluded_from_analysis",
        manifest.get("test_events_passed_to_analytical_code") is False,
        f"passed={manifest.get('test_events_passed_to_analytical_code')}")
    add("test_queries_absent", manifest.get("test_queries_built") is False,
        f"built={manifest.get('test_queries_built')}")
    add("test_metrics_absent", manifest.get("test_metrics_computed") is False,
        f"computed={manifest.get('test_metrics_computed')}")
    add("primary_threshold_locked",
        manifest.get("protocol", {}).get("positive_rating_threshold") == 4.0,
        f"threshold={manifest.get('protocol', {}).get('positive_rating_threshold')}")
    add("primary_preprocessing_locked",
        manifest.get("protocol", {}).get("primary_preprocessing") == "raw",
        f"preprocessing={manifest.get('protocol', {}).get('primary_preprocessing')}")
    add("r0_checks_present", not checks.empty, f"rows={len(checks)}")
    add("all_r0_checks_pass",
        not checks.empty and bool((checks.status == "PASS").all()),
        f"failures={int((checks.status != 'PASS').sum()) if len(checks) else 0}")

    queries = int(summary.get("validation_queries", 0))
    evaluable = int(summary.get("validation_evaluable_users", 0))
    coverage = summary.get("validation_target_catalog_coverage")
    add("validation_cohort_nonempty", queries > 0, f"queries={queries}")
    add("evaluable_cohort_consistent", 0 < evaluable <= queries,
        f"evaluable={evaluable}, queries={queries}")
    add("catalog_coverage_valid",
        isinstance(coverage, (int, float)) and 0.0 <= coverage <= 1.0,
        f"coverage={coverage}")
    add("summary_test_status_matches",
        summary.get("test_status") == manifest.get("test_status"),
        f"summary={summary.get('test_status')}, manifest={manifest.get('test_status')}")

    outputs = manifest.get("outputs", {})
    required = {
        "cohort_summary.csv", "r0_checks.csv", "r0_summary.json",
        "training_positive_catalog.parquet",
        "training_positive_user_cohorts.parquet", "validation_queries.parquet",
    }
    add("required_outputs_registered", required <= set(outputs),
        f"missing={sorted(required - set(outputs))}")
    for name in sorted(required):
        path = r0_dir / name
        registered = outputs.get(name, {})
        add(f"output_exists::{name}", path.is_file(), str(path))
        if path.is_file():
            actual = sha256(path)
            add(f"output_hash::{name}", registered.get("sha256") == actual,
                f"registered={registered.get('sha256')}, actual={actual}")

    return pd.DataFrame(rows)
