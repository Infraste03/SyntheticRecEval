from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.generators.common import file_sha256


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def run(comparison_dir: Path, output_dir: Path) -> None:
    manifest_path = comparison_dir / "comparison_manifest.json"
    checks_path = comparison_dir / "comparison_checks.csv"
    paired_path = comparison_dir / "paired_query_metrics.parquet"
    gaps_path = comparison_dir / "condition_algorithm_gaps.csv"
    real_path = comparison_dir / "real_paired_bootstrap.csv"
    fidelity_path = comparison_dir / "synthetic_gap_fidelity.csv"
    required = (manifest_path, checks_path, paired_path, gaps_path, real_path, fidelity_path)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    manifest = load_json(manifest_path)
    upstream_checks = pd.read_csv(checks_path)
    gaps = pd.read_csv(gaps_path)
    real = pd.read_csv(real_path)
    fidelity = pd.read_csv(fidelity_path)
    checks: list[dict[str, str]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append(
            {"check": name, "status": "PASS" if passed else "FAIL", "detail": detail}
        )

    add("manifest_pass", manifest.get("status") == "PASS", str(manifest.get("status")))
    add(
        "phase",
        manifest.get("phase") == "B2C_R2_R3_LOCKED_VALIDATION_COMPARISON",
        str(manifest.get("phase")),
    )
    add(
        "analysis_timing_recorded",
        manifest.get("analysis_design_stage")
        == "post_aggregate_pre_query_level_analysis_plan",
        str(manifest.get("analysis_design_stage")),
    )
    add(
        "upstream_checks_pass",
        bool((upstream_checks["status"] == "PASS").all()),
        f"failures={(upstream_checks['status'] != 'PASS').sum()}",
    )
    add("condition_metric_rows", len(gaps) == 84, f"rows={len(gaps)}")
    add("real_summary_rows", len(real) == 4, f"rows={len(real)}")
    add("fidelity_rows", len(fidelity) == 8, f"rows={len(fidelity)}")
    add(
        "registered_primary_contrast",
        manifest.get("primary_metric") == "ndcg_at_10"
        and manifest.get("primary_task") == "repeat_allowed"
        and manifest.get("difference_direction") == "item_knn_minus_bpr",
        f"{manifest.get('primary_task')}::{manifest.get('primary_metric')}::{manifest.get('difference_direction')}",
    )
    add(
        "test_excluded",
        manifest.get("test_status") == "SEALED_NOT_ANALYZED"
        and manifest.get("test_events_passed_to_analytical_code") is False
        and manifest.get("test_queries_loaded") is False
        and manifest.get("test_metrics_computed") is False
        and manifest.get("final_test_authorized") is False,
        str(manifest.get("test_status")),
    )

    for path in (checks_path, paired_path, gaps_path, real_path, fidelity_path):
        recorded = manifest.get("outputs", {}).get(path.name, {}).get("sha256")
        observed = file_sha256(path)
        add(
            f"hash::{path.name}",
            recorded == observed,
            f"recorded={recorded}, observed={observed}",
        )

    primary_real = real[
        (real["task"] == "repeat_allowed") & (real["metric"] == "ndcg_at_10")
    ]
    primary_fidelity = fidelity[
        (fidelity["task"] == "repeat_allowed")
        & (fidelity["metric"] == "ndcg_at_10")
    ].sort_values("source")
    add("one_primary_real_row", len(primary_real) == 1, f"rows={len(primary_real)}")
    add("two_primary_synthetic_rows", len(primary_fidelity) == 2, f"rows={len(primary_fidelity)}")

    lock_checks = pd.DataFrame(checks)
    failures = lock_checks[lock_checks["status"] != "PASS"]
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_checks_path = output_dir / "comparison_lock_checks.csv"
    lock_checks.to_csv(lock_checks_path, index=False)

    primary_real_records = json.loads(primary_real.to_json(orient="records"))
    primary_real_record = primary_real_records[0] if len(primary_real_records) == 1 else None
    primary_synthetic_records = json.loads(primary_fidelity.to_json(orient="records"))
    decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_R2_R3_COMPARISON_FINAL_LOCK",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "comparison_manifest_sha256": file_sha256(manifest_path),
        "comparison_config_sha256": manifest.get("config_sha256"),
        "r2_lock_sha256": manifest.get("r2_lock_sha256"),
        "r3_lock_sha256": manifest.get("r3_lock_sha256"),
        "paired_query_metrics_sha256": file_sha256(paired_path),
        "condition_algorithm_gaps_sha256": file_sha256(gaps_path),
        "real_paired_bootstrap_sha256": file_sha256(real_path),
        "synthetic_gap_fidelity_sha256": file_sha256(fidelity_path),
        "lock_checks_sha256": file_sha256(lock_checks_path),
        "analysis_design_stage": manifest.get("analysis_design_stage"),
        "primary_contrast": {
            "task": "repeat_allowed",
            "metric": "ndcg_at_10",
            "difference_direction": "item_knn_minus_bpr",
            "real": primary_real_record,
            "synthetic": primary_synthetic_records,
        },
        "interpretation_status": "validation_only_post_aggregate_pre_query_level_plan",
        "test_status": "SEALED_NOT_ANALYZED",
        "pretest_protocol_design_authorized": failures.empty,
        "final_test_authorized": False,
        "failed_checks": failures["check"].tolist(),
    }
    decision_path = output_dir / "comparison_lock_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not failures.empty:
        raise RuntimeError(f"Comparison lock failed: {failures['check'].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--comparison-dir",
        type=Path,
        default=Path("results/recommenders/prime_pantry/v1/r2_r3_comparison"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/recommenders/prime_pantry/v1/r2_r3_comparison_lock"),
    )
    args = parser.parse_args()
    run(args.comparison_dir, args.output_dir)


if __name__ == "__main__":
    main()
