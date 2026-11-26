from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.generators.common import file_sha256


LOCKED_SOURCES = [
    "configs/experiments/prime_pantry_final_test_protocol.yaml",
    "configs/experiments/prime_pantry_recommender_protocol.yaml",
    "scripts/run_prime_pantry_final_test.py",
    "scripts/lock_prime_pantry_final_test_protocol.py",
    "scripts/evaluate_b2b_recommender_r3.py",
    "src/synthetic_rec_eval/evaluation/prime_pantry_final_test_protocol.py",
    "src/synthetic_rec_eval/evaluation/prime_pantry_recommender_protocol.py",
    "src/synthetic_rec_eval/evaluation/prime_pantry_baselines.py",
    "src/synthetic_rec_eval/evaluation/prime_pantry_item_knn.py",
    "src/synthetic_rec_eval/evaluation/bpr.py",
    "tests/test_prime_pantry_final_test_protocol.py",
    "tests/test_prime_pantry_final_test_gate.py",
]


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def run(config_path: Path, output_dir: Path) -> None:
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    experiment = config["experiment"]
    temporal = config["temporal_protocol"]
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    expected_phases = {
        "r0": "B2C_R0_LOCK",
        "r1": "B2C_R1_FINAL_LOCK",
        "r2": "B2C_R2_FINAL_LOCK",
        "r3": "B2C_R3_FINAL_LOCK",
        "r2_r3_comparison": "B2C_R2_R3_COMPARISON_FINAL_LOCK",
    }
    upstream = {}
    for name, value in config["upstream_locks"].items():
        path = Path(value)
        exists = path.is_file()
        add(f"{name}_lock_exists", exists, str(path))
        if exists:
            lock = load_json(path)
            upstream[name] = {"path": path, "lock": lock}
            add(
                f"{name}_lock_pass",
                lock.get("status") == "PASS" and lock.get("phase") == expected_phases[name],
                f"{lock.get('status')}::{lock.get('phase')}",
            )
            add(
                f"{name}_test_sealed",
                lock.get("test_status") == "SEALED_NOT_ANALYZED",
                str(lock.get("test_status")),
            )
    comparison = upstream.get("r2_r3_comparison", {}).get("lock", {})
    add(
        "comparison_authorizes_pretest_design",
        comparison.get("pretest_protocol_design_authorized") is True,
        str(comparison.get("pretest_protocol_design_authorized")),
    )
    add(
        "no_upstream_final_test_authorization",
        all(entry["lock"].get("final_test_authorized") is not True for entry in upstream.values()),
        "authorization must originate only from this lock",
    )

    times = [
        pd.Timestamp(temporal["training_end"]),
        pd.Timestamp(temporal["validation_start"]),
        pd.Timestamp(temporal["validation_end"]),
        pd.Timestamp(temporal["test_start"]),
        pd.Timestamp(temporal["test_end"]),
    ]
    add(
        "temporal_windows_ordered",
        times[0] < times[1] <= times[2] < times[3] <= times[4],
        "training < validation < test",
    )
    add(
        "frozen_training_only",
        temporal.get("model_training_window") == "frozen_original_training_only",
        str(temporal.get("model_training_window")),
    )
    add(
        "test_cannot_modify_models",
        temporal.get("test_may_not_fit_select_or_modify_any_model") is True,
        "explicit gate",
    )
    add(
        "models_predeclared",
        config["models"]["primary"]
        == ["global_popularity", "time_decayed_popularity", "item_knn", "bpr"],
        json.dumps(config["models"]["primary"]),
    )
    frozen = config["models"]["frozen_parameters"]
    add("decay_frozen", frozen["time_decayed_popularity"] == {"half_life_days": 730.0}, str(frozen["time_decayed_popularity"]))
    add("item_knn_frozen", frozen["item_knn"] == {"neighbors": 200, "shrinkage": 100.0, "minimum_support": 2}, str(frozen["item_knn"]))
    add(
        "bpr_frozen",
        all(frozen["bpr"].get(key) == value for key, value in {
            "embedding_size": 32,
            "learning_rate": 0.01,
            "regularization": 0.01,
            "epochs": 60,
            "batch_size": 4096,
            "model_seeds": [4101, 4102, 4103],
        }.items()),
        "locked R3 configuration",
    )
    primary = config["primary_analysis"]
    add(
        "primary_analysis_predeclared",
        primary["population"] == "all_evaluable_returning_test_users"
        and primary["task"] == "repeat_allowed"
        and primary["metrics"] == ["ndcg_at_10", "recall_at_10"]
        and len(primary["source_contrasts"]) == 3,
        json.dumps(primary, sort_keys=True),
    )
    add(
        "bootstrap_predeclared",
        primary["uncertainty"]["method"] == "paired_hierarchical_bootstrap"
        and int(primary["uncertainty"]["resamples"]) == 5000,
        str(primary["uncertainty"]),
    )
    add(
        "multiplicity_predeclared",
        primary["multiplicity"]["method"] == "holm"
        and float(primary["multiplicity"]["alpha"]) == 0.05,
        str(primary["multiplicity"]),
    )

    locked_hashes = {}
    for relative in LOCKED_SOURCES:
        path = ROOT / relative
        add(f"source_exists::{relative}", path.is_file(), relative)
        if path.is_file():
            locked_hashes[relative] = file_sha256(path)

    final_output = Path(experiment["output_dir"])
    prior_markers = [
        final_output / "test_queries.parquet",
        final_output / "query_metrics.parquet",
        final_output / "final_test_manifest.json",
    ]
    add(
        "test_not_previously_materialized",
        not any(path.exists() for path in prior_markers),
        str([str(path) for path in prior_markers if path.exists()]),
    )

    check_frame = pd.DataFrame(checks)
    failures = check_frame[check_frame.status != "PASS"]
    output_dir.mkdir(parents=True, exist_ok=True)
    checks_path = output_dir / "pretest_lock_checks.csv"
    check_frame.to_csv(checks_path, index=False)
    decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_FINAL_TEST_PROTOCOL_LOCK",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": str(config_path),
        "protocol_sha256": file_sha256(config_path),
        "upstream_locks": {
            name: {"path": str(entry["path"]), "sha256": file_sha256(entry["path"])}
            for name, entry in upstream.items()
        },
        "locked_sources": locked_hashes,
        "pretest_lock_checks_sha256": file_sha256(checks_path),
        "metadata_only_validation": True,
        "raw_dataset_loaded": False,
        "test_events_materialized": False,
        "test_queries_built": False,
        "test_metrics_computed": False,
        "checks": len(check_frame),
        "failures": len(failures),
        "final_test_execution_authorized": failures.empty,
    }
    decision_path = output_dir / "pretest_lock_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not failures.empty:
        raise RuntimeError(f"Pretest lock failed: {failures.check.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/prime_pantry_final_test_protocol.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/recommenders/prime_pantry/v1/pretest_lock"),
    )
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
