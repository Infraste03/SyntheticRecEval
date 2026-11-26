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


EXPECTED_SOURCES = {"real_training", "G1_aggregate", "G2_behavior_aware"}
EXPECTED_TASKS = {"repeat_allowed", "unseen_only"}
EXPECTED_MODEL_SEEDS = {4101, 4102, 4103}
EXPECTED_GENERATOR_SEEDS = set(range(2101, 2111))
EXPECTED_CONDITIONS = 126


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def run(r3_dir: Path, output_dir: Path) -> None:
    manifest_path = r3_dir / "r3b_manifest.json"
    metrics_path = r3_dir / "condition_metrics.csv"
    query_metrics_path = r3_dir / "query_metrics.parquet"
    curves_path = r3_dir / "training_curves.csv"
    upstream_checks_path = r3_dir / "r3b_checks.csv"

    required = (
        manifest_path,
        metrics_path,
        query_metrics_path,
        curves_path,
        upstream_checks_path,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    manifest = load_json(manifest_path)
    metrics = pd.read_csv(metrics_path)
    upstream_checks = pd.read_csv(upstream_checks_path)
    checks: list[dict[str, str]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append(
            {"check": name, "status": "PASS" if passed else "FAIL", "detail": detail}
        )

    add("manifest_pass", manifest.get("status") == "PASS", str(manifest.get("status")))
    add(
        "phase",
        manifest.get("phase") == "B2C_R3B_OFFICIAL_BPR_VALIDATION",
        str(manifest.get("phase")),
    )
    add(
        "conditions_complete",
        len(metrics)
        == manifest.get("conditions_completed")
        == manifest.get("expected_conditions")
        == EXPECTED_CONDITIONS,
        f"{len(metrics)}/{EXPECTED_CONDITIONS}",
    )
    add(
        "upstream_checks_pass",
        bool((upstream_checks["status"] == "PASS").all()),
        f"failures={(upstream_checks['status'] != 'PASS').sum()}",
    )
    add("sources", set(metrics["source"]) == EXPECTED_SOURCES, str(sorted(metrics["source"].unique())))
    add("tasks", set(metrics["task"]) == EXPECTED_TASKS, str(sorted(metrics["task"].unique())))
    add(
        "model_seeds",
        set(metrics["model_seed"].astype(int)) == EXPECTED_MODEL_SEEDS,
        str(sorted(metrics["model_seed"].unique())),
    )

    real = metrics[metrics["source"] == "real_training"]
    synthetic = metrics[metrics["source"] != "real_training"]
    synthetic_seeds = set(synthetic["generator_seed"].dropna().astype(int))
    add(
        "real_condition_structure",
        len(real) == 6 and real["generator_seed"].isna().all(),
        f"rows={len(real)}, generator_seed_null={real['generator_seed'].isna().all()}",
    )
    add(
        "synthetic_condition_structure",
        len(synthetic) == 120 and synthetic_seeds == EXPECTED_GENERATOR_SEEDS,
        f"rows={len(synthetic)}, seeds={sorted(synthetic_seeds)}",
    )
    add(
        "metrics_finite",
        bool(
            metrics[["recall_at_10", "ndcg_at_10", "hit_rate_at_10", "map_at_10"]]
            .notna()
            .all()
            .all()
        ),
        "all official condition metrics",
    )
    add(
        "test_excluded",
        manifest.get("test_status") == "SEALED_NOT_ANALYZED"
        and manifest.get("test_events_passed_to_analytical_code") is False
        and manifest.get("test_queries_loaded") is False
        and manifest.get("test_metrics_computed") is False,
        str(manifest.get("test_status")),
    )

    for path in (metrics_path, query_metrics_path, curves_path, upstream_checks_path):
        recorded = manifest.get("outputs", {}).get(path.name, {}).get("sha256")
        observed = file_sha256(path)
        add(f"hash::{path.name}", recorded == observed, f"recorded={recorded}, observed={observed}")

    lock_checks = pd.DataFrame(checks)
    failures = lock_checks[lock_checks["status"] != "PASS"]
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_checks.to_csv(output_dir / "r3_lock_checks.csv", index=False)

    metric_columns = ["recall_at_10", "ndcg_at_10", "hit_rate_at_10", "map_at_10"]
    summary = (
        metrics.groupby(["source", "task"], dropna=False)[metric_columns]
        .agg(["mean", "min", "max", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(column).rstrip("_") for column in summary.columns]
    summary_path = output_dir / "r3_metrics_by_source.csv"
    summary.to_csv(summary_path, index=False)

    decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_R3_FINAL_LOCK",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "r3b_manifest_sha256": file_sha256(manifest_path),
        "condition_metrics_sha256": file_sha256(metrics_path),
        "query_metrics_sha256": file_sha256(query_metrics_path),
        "training_curves_sha256": file_sha256(curves_path),
        "summary_sha256": file_sha256(summary_path),
        "locked_config": manifest.get("locked_config"),
        "conditions_completed": len(metrics),
        "interpretation_status": "descriptive_validation_only_no_inferential_claim",
        "test_status": manifest.get("test_status"),
        "cross_model_validation_analysis_authorized": failures.empty,
        "final_test_authorized": False,
        "failed_checks": failures["check"].tolist(),
    }
    decision_path = output_dir / "r3_lock_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))

    if not failures.empty:
        raise RuntimeError(f"R3 lock failed: {failures['check'].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--r3-dir",
        type=Path,
        default=Path("results/recommenders/prime_pantry/v1/r3_official"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/recommenders/prime_pantry/v1/r3_lock"),
    )
    args = parser.parse_args()
    run(args.r3_dir, args.output_dir)


if __name__ == "__main__":
    main()
