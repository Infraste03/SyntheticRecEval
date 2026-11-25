from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.generators.common import file_sha256


MANIFESTS = {
    "r0": Path("results/recommenders/b2b/v1/r0/r0_manifest.json"),
    "r1": Path("results/recommenders/b2b/v1/r1/r1_manifest.json"),
    "r2": Path("results/recommenders/b2b/v1/r2/r2_manifest.json"),
    "r2_freeze": Path("results/recommenders/b2b/v1/r2/freeze/r2_freeze_decision.json"),
    "r3": Path("results/recommenders/b2b/v1/r3/confirmatory/confirmatory_manifest.json"),
    "r4": Path("results/recommenders/b2b/v1/r4/confirmatory/confirmatory_manifest.json"),
}

LOCKED_SOURCE_PATHS = [
    "configs/experiments/b2b_final_test_protocol.yaml",
    "configs/experiments/b2b_recommender_protocol.yaml",
    "configs/experiments/b2b_recommender_bpr.yaml",
    "configs/experiments/b2b_recommender_tifu.yaml",
    "configs/experiments/b2b_recommender_tifu_diagnostics.yaml",
    "scripts/evaluate_b2b_recommender_r1.py",
    "scripts/evaluate_b2b_recommender_r2.py",
    "scripts/evaluate_b2b_recommender_r3.py",
    "scripts/evaluate_b2b_recommender_r4.py",
    "scripts/lock_b2b_final_test_protocol.py",
    "src/synthetic_rec_eval/evaluation/item_knn.py",
    "src/synthetic_rec_eval/evaluation/bpr.py",
    "src/synthetic_rec_eval/evaluation/tifu_knn.py",
    "tests/test_item_knn.py",
    "tests/test_final_test_protocol_lock.py",
]


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=check, text=True, capture_output=True
    )


def check_row(rows, name, passed, detail):
    rows.append({
        "check": name, "status": "PASS" if passed else "FAIL", "detail": str(detail)
    })


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def lock(config_path: Path, output_dir: Path) -> None:
    config_path = (ROOT / config_path).resolve()
    output_dir = (ROOT / output_dir).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rows = []

    # This script intentionally has no dataset loader import and reads metadata only.
    manifests = {}
    for name, relative in MANIFESTS.items():
        path = ROOT / relative
        check_row(rows, f"{name}_manifest_exists", path.exists(), relative)
        if path.exists():
            manifests[name] = load_json(path)

    for name in ("r0", "r1", "r2", "r3", "r4"):
        if name in manifests:
            check_row(rows, f"{name}_passed", manifests[name].get("status") == "PASS",
                      manifests[name].get("status"))
    if "r2_freeze" in manifests:
        check_row(rows, "r2_freeze_passed",
                  manifests["r2_freeze"].get("status") == "PASS"
                  and manifests["r2_freeze"].get("test_window_used") is False,
                  manifests["r2_freeze"].get("status"))

    sealed = True
    seal_details = []
    for name in ("r0", "r1", "r2", "r3", "r4"):
        manifest = manifests.get(name, {})
        for key in (
            "test_events_materialized", "test_queries_built", "test_queries_loaded",
            "test_metrics_computed",
        ):
            if key in manifest:
                seal_details.append(f"{name}.{key}={manifest[key]}")
                sealed &= manifest[key] is False
    check_row(rows, "test_remained_sealed_in_all_manifests", sealed, "; ".join(seal_details))

    tags = config["frozen_tags"]
    tag_commits = {}
    for role, tag in tags.items():
        result = git("rev-parse", f"{tag}^{{}}", check=False)
        exists = result.returncode == 0
        check_row(rows, f"tag_{role}_exists", exists, tag)
        if exists:
            commit = result.stdout.strip()
            tag_commits[role] = commit
            ancestor = git("merge-base", "--is-ancestor", commit, "HEAD", check=False)
            check_row(rows, f"tag_{role}_is_ancestor_of_head", ancestor.returncode == 0,
                      f"{tag}={commit}")

    changed = []
    for path in LOCKED_SOURCE_PATHS:
        result = git("diff", "--quiet", "HEAD", "--", path, check=False)
        untracked = git("ls-files", "--error-unmatch", path, check=False).returncode != 0
        if result.returncode != 0 or untracked:
            changed.append(path)
    check_row(rows, "frozen_model_sources_match_head", not changed,
              f"changed_or_untracked={changed}")

    protocol = config["temporal_protocol"]
    ordered = (
        pd.Timestamp(protocol["training_end"])
        < pd.Timestamp(protocol["validation_start"])
        <= pd.Timestamp(protocol["validation_end"])
        < pd.Timestamp(protocol["test_start"])
        <= pd.Timestamp(protocol["test_end"])
    )
    check_row(rows, "temporal_windows_ordered_and_disjoint", ordered, protocol)
    check_row(rows, "test_cannot_modify_models",
              protocol["test_may_not_fit_select_or_modify_any_model"] is True,
              "explicit protocol gate")

    primary = config["primary_analysis"]
    check_row(rows, "primary_analysis_narrow_and_predeclared",
              primary["population"] == "all_evaluable_real_users"
              and primary["task"] == "repeat_allowed"
              and primary["metrics"] == ["recall_at_10", "ndcg_at_10"]
              and len(primary["contrasts"]) == 5,
              json.dumps(primary, sort_keys=True))
    check_row(rows, "multiplicity_control_predeclared",
              primary["multiplicity"]["method"] == "holm"
              and float(primary["multiplicity"]["alpha"]) == 0.05,
              primary["multiplicity"])
    check_row(rows, "bootstrap_predeclared",
              primary["uncertainty"]["method"] == "paired_hierarchical_bootstrap"
              and int(primary["uncertainty"]["resamples"]) == 5000,
              primary["uncertainty"])

    checks = pd.DataFrame(rows)
    failures = checks[checks.status == "FAIL"]
    output_dir.mkdir(parents=True, exist_ok=True)
    checks.to_csv(output_dir / "pretest_lock_checks.csv", index=False)
    decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2B_FINAL_TEST_PROTOCOL_LOCK",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": str(config_path.relative_to(ROOT)),
        "protocol_sha256": file_sha256(config_path),
        "repository_head": git("rev-parse", "HEAD").stdout.strip(),
        "frozen_tag_commits": tag_commits,
        "manifests": {
            name: {"path": str(path), "sha256": file_sha256(ROOT / path)}
            for name, path in MANIFESTS.items() if (ROOT / path).exists()
        },
        "metadata_only_validation": True,
        "raw_dataset_loaded": False,
        "test_events_materialized": False,
        "test_queries_built": False,
        "test_metrics_computed": False,
        "checks": len(checks), "failures": len(failures),
        "final_test_execution_authorized": failures.empty,
    }
    (output_dir / "pretest_lock_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not failures.empty:
        print(failures.to_string(index=False))
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="Lock B2B final-test analysis without loading test data")
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_final_test_protocol.yaml"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/recommenders/b2b/v1/pretest_lock"),
    )
    args = parser.parse_args()
    lock(args.config, args.output_dir)


if __name__ == "__main__":
    main()
