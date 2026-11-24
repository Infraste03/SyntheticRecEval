from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.generators.common import file_sha256


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def git_value(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, text=True, capture_output=True
    )
    return result.stdout.strip()


def add(checks: list[dict], name: str, passed: bool, detail: str) -> None:
    checks.append({
        "check": name, "status": "PASS" if passed else "FAIL", "detail": detail
    })


def freeze(config_path: Path, results_dir: Path) -> None:
    config_path = (ROOT / config_path).resolve()
    results_dir = (ROOT / results_dir).resolve()
    r0_path = results_dir.parent / "r0" / "r0_manifest.json"
    r1_path = results_dir.parent / "r1" / "r1_manifest.json"
    r2_path = results_dir / "r2_manifest.json"
    selected_path = results_dir / "selected_hyperparameters.json"
    checks_path = results_dir / "r2_checks.csv"
    stability_path = results_dir / "item_knn_hyperparameter_stability.csv"
    bootstrap_path = results_dir / "paired_two_level_bootstrap.csv"

    dirty = git_value("status", "--porcelain")
    if dirty:
        raise RuntimeError(
            "Commit the reviewed R0-R2 code and protocol configuration before freezing"
        )
    commit = git_value("rev-parse", "HEAD")
    branch = git_value("rev-parse", "--abbrev-ref", "HEAD")
    r0, r1, r2 = load_json(r0_path), load_json(r1_path), load_json(r2_path)
    selected = load_json(selected_path)
    checks: list[dict] = []

    config_hash = file_sha256(config_path)
    add(checks, "r0_passed", r0.get("status") == "PASS", r0.get("status", "missing"))
    add(checks, "r1_passed", r1.get("status") == "PASS", r1.get("status", "missing"))
    add(checks, "r2_passed", r2.get("status") == "PASS", r2.get("status", "missing"))
    add(checks, "same_frozen_config_hash",
        r0.get("config_sha256") == r1.get("config_sha256") == r2.get("config_sha256") == config_hash,
        config_hash)
    add(checks, "r2_links_frozen_upstream_manifests",
        r2.get("r0_manifest_sha256") == file_sha256(r0_path)
        and r2.get("r1_manifest_sha256") == file_sha256(r1_path),
        "R0/R1 manifest hashes")
    add(checks, "test_remained_sealed",
        r0.get("test_events_materialized") is False
        and r0.get("test_queries_built") is False
        and r0.get("test_metrics_computed") is False
        and r1.get("test_queries_loaded") is False
        and r1.get("test_metrics_computed") is False
        and r2.get("test_queries_loaded") is False
        and r2.get("test_metrics_computed") is False
        and selected.get("test_used") is False,
        "R0/R1/R2 manifests and selected parameters")
    add(checks, "expected_evaluation_cardinality",
        int(r2.get("validation_users", -1)) == 121
        and int(r2.get("source_artifacts", -1)) == 31
        and int(r2.get("catalog_items", -1)) == 17950,
        f"users={r2.get('validation_users')}, sources={r2.get('source_artifacts')}, "
        f"items={r2.get('catalog_items')}")
    item_knn = selected.get("basket_item_knn", {})
    add(checks, "selected_parameters_match_manifest",
        int(item_knn.get("neighbor_k", -1)) == int(r2.get("selected_neighbor_k", -2)) == 5
        and float(item_knn.get("shrinkage", -1)) == float(r2.get("selected_shrinkage", -2)) == 100.0
        and int(item_knn.get("query_baskets", -1)) == int(r2.get("query_baskets", -2)) == 1,
        json.dumps(item_knn, sort_keys=True))
    add(checks, "selection_transferred_unchanged",
        selected.get("transferred_unchanged_to_synthetic_sources") is True,
        "selected_hyperparameters.json")
    add(checks, "grid_amendment_documented",
        selected.get("grid_amendment", {}).get("generator_results_not_used_to_select_grid") is True,
        json.dumps(selected.get("grid_amendment", {}), sort_keys=True))

    r2_checks = pd.read_csv(checks_path)
    add(checks, "all_r2_runtime_checks_pass",
        not r2_checks.empty and r2_checks.status.eq("PASS").all(),
        f"checks={len(r2_checks)}")
    stability = pd.read_csv(stability_path)
    add(checks, "hyperparameter_bootstrap_complete",
        int(stability.selection_count.sum()) == int(r2.get("bootstrap_resamples", -1))
        and abs(float(stability.selection_probability.sum()) - 1.0) < 1e-9,
        f"selections={int(stability.selection_count.sum())}")
    bootstrap = pd.read_csv(bootstrap_path)
    required_comparisons = {
        ("G1", "Real"), ("G2", "Real"), ("G3-U2S", "Real"),
        ("G3-U2S", "G1"), ("G3-U2S", "G2"),
    }
    observed_comparisons = set(zip(bootstrap.left_source, bootstrap.right_source))
    add(checks, "paired_bootstrap_complete",
        required_comparisons <= observed_comparisons
        and bootstrap.bootstrap_resamples.eq(int(r2.get("bootstrap_resamples", -1))).all(),
        f"rows={len(bootstrap)}, comparisons={len(observed_comparisons)}")

    changed_outputs = []
    for name, metadata in r2.get("outputs", {}).items():
        path = results_dir / name
        if not path.exists() or file_sha256(path) != metadata.get("sha256"):
            changed_outputs.append(name)
    add(checks, "all_r2_output_hashes_unchanged", not changed_outputs,
        f"outputs={len(r2.get('outputs', {}))}, changed={changed_outputs}")

    table = pd.DataFrame(checks)
    failures = table[table.status == "FAIL"]
    output_dir = results_dir / "freeze"
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "r2_freeze_checks.csv", index=False)
    decision = {
        "freeze_name": "b2b_basket_item_knn_r2_v1",
        "status": "PASS" if failures.empty else "FAIL",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {"commit": commit, "branch": branch},
        "protocol_config": {"path": str(config_path), "sha256": config_hash},
        "r0_manifest_sha256": file_sha256(r0_path),
        "r1_manifest_sha256": file_sha256(r1_path),
        "r2_manifest_sha256": file_sha256(r2_path),
        "frozen_model": {
            "name": "basket_item_knn", "neighbor_k": 5,
            "shrinkage": 100.0, "query_baskets": 1,
        },
        "selection_instability_reported": True,
        "test_window_used": False,
        "next_phase_authorized": failures.empty,
        "checks": len(table), "failures": len(failures),
    }
    decision_path = output_dir / "r2_freeze_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    if not failures.empty:
        print(failures.to_string(index=False), flush=True)
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze audited B2B recommender R2")
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_recommender_protocol.yaml"),
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("results/recommenders/b2b/v1/r2"),
    )
    args = parser.parse_args()
    freeze(args.config, args.results_dir)


if __name__ == "__main__":
    main()
