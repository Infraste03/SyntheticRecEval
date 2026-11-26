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
    return json.loads(path.read_text(encoding="utf-8"))


def run(final_dir: Path, pretest_dir: Path, output_dir: Path) -> None:
    final_manifest_path = final_dir / "final_test_manifest.json"
    analysis_dir = final_dir / "analysis"
    analysis_manifest_path = analysis_dir / "final_analysis_manifest.json"
    amendment_path = pretest_dir / "amendment_001.json"
    amended_lock_path = pretest_dir / "pretest_lock_decision.json"
    original_lock_path = pretest_dir / "pretest_lock_decision_before_amendment_001.json"
    required = [
        final_manifest_path, analysis_manifest_path, amendment_path,
        amended_lock_path, original_lock_path,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    final_manifest = load_json(final_manifest_path)
    analysis_manifest = load_json(analysis_manifest_path)
    amendment = load_json(amendment_path)
    amended_lock = load_json(amended_lock_path)
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    add("final_test_pass", final_manifest.get("status") == "PASS", str(final_manifest.get("status")))
    add("final_test_once", final_manifest.get("test_status") == "ANALYZED_ONCE", str(final_manifest.get("test_status")))
    add("conditions_complete", final_manifest.get("conditions_completed") == final_manifest.get("expected_conditions") == 252, f"{final_manifest.get('conditions_completed')}/252")
    add("no_selection", final_manifest.get("no_selection_performed") is True, str(final_manifest.get("no_selection_performed")))
    add("analysis_pass", analysis_manifest.get("status") == "PASS", str(analysis_manifest.get("status")))
    add("analysis_no_refit", analysis_manifest.get("test_status") == "ANALYZED_ONCE_NO_REFIT_NO_RESELECTION", str(analysis_manifest.get("test_status")))
    add("amendment_pass", amendment.get("status") == "PASS" and amendment.get("single_retry_authorized") is True, str(amendment.get("amendment_id")))
    add("audited_retry", amended_lock.get("authorization_kind") == "AUDITED_SINGLE_RETRY_AFTER_PRE_MATERIALIZATION_FAILURE", str(amended_lock.get("authorization_kind")))

    stable_final_outputs = [
        "condition_metrics.csv", "query_metrics.parquet", "training_curves.csv",
        "structural_diagnostics.csv", "test_queries.parquet", "test_query_checks.csv",
        "test_query_summary.json", "final_test_checks.csv",
    ]
    for name in stable_final_outputs:
        path = final_dir / name
        recorded = final_manifest.get("outputs", {}).get(name, {}).get("sha256")
        add(f"hash::final::{name}", path.is_file() and file_sha256(path) == recorded, name)
    for name, metadata in analysis_manifest.get("outputs", {}).items():
        path = analysis_dir / name
        add(f"hash::analysis::{name}", path.is_file() and file_sha256(path) == metadata.get("sha256"), name)

    bootstrap = pd.read_csv(analysis_dir / "final_hierarchical_bootstrap.csv")
    ranks = pd.read_csv(analysis_dir / "final_rank_preservation.csv")
    primary_ranks = ranks[(ranks.task == "repeat_allowed") & (ranks.metric == "ndcg_at_10")]
    add("primary_rank_rows", len(primary_ranks) == 2, f"rows={len(primary_ranks)}")
    add("primary_bootstrap_rows", len(bootstrap) == 24, f"rows={len(bootstrap)}")
    add("holm_complete", bootstrap.holm_adjusted_p.notna().all(), f"rows={len(bootstrap)}")

    check_frame = pd.DataFrame(checks)
    failures = check_frame[check_frame.status != "PASS"]
    output_dir.mkdir(parents=True, exist_ok=True)
    checks_path = output_dir / "b2c_final_lock_checks.csv"
    check_frame.to_csv(checks_path, index=False)
    decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_EXPERIMENTAL_PROGRAM_FINAL_LOCK",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "final_test_manifest_sha256": file_sha256(final_manifest_path),
        "final_analysis_manifest_sha256": file_sha256(analysis_manifest_path),
        "amendment_001_sha256": file_sha256(amendment_path),
        "amended_pretest_lock_sha256": file_sha256(amended_lock_path),
        "original_pretest_lock_sha256": file_sha256(original_lock_path),
        "final_query_metrics_sha256": file_sha256(final_dir / "query_metrics.parquet"),
        "final_bootstrap_sha256": file_sha256(analysis_dir / "final_hierarchical_bootstrap.csv"),
        "final_rank_preservation_sha256": file_sha256(analysis_dir / "final_rank_preservation.csv"),
        "lock_checks_sha256": file_sha256(checks_path),
        "evaluable_test_users": final_manifest.get("query_summary", {}).get("evaluable_test_users"),
        "conditions_completed": final_manifest.get("conditions_completed"),
        "primary_rank_preservation": json.loads(primary_ranks.to_json(orient="records")),
        "holm_significant_contrasts": int(bootstrap.holm_significant_0_05.sum()),
        "reporting_anomalies": analysis_manifest.get("reporting_anomalies", []),
        "test_status": "ANALYZED_ONCE_FINAL_LOCKED",
        "further_test_execution_authorized": False,
        "paper_artifact_generation_authorized": failures.empty,
        "failed_checks": failures.check.tolist(),
    }
    (output_dir / "b2c_final_lock_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not failures.empty:
        raise RuntimeError(f"B2C final lock failed: {failures.check.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-dir", type=Path, default=Path("results/recommenders/prime_pantry/v1/final_test"))
    parser.add_argument("--pretest-dir", type=Path, default=Path("results/recommenders/prime_pantry/v1/pretest_lock"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/recommenders/prime_pantry/v1/final_lock"))
    args = parser.parse_args()
    run(args.final_dir, args.pretest_dir, args.output_dir)


if __name__ == "__main__":
    main()
