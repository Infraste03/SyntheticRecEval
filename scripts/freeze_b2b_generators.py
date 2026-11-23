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


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def git_value(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True,
        text=True, capture_output=True,
    )
    return result.stdout.strip()


def require_clean_worktree() -> tuple[str, str]:
    dirty = git_value("status", "--porcelain")
    if dirty:
        raise RuntimeError(
            "Commit the reviewed generator code before creating the final freeze"
        )
    return git_value("rev-parse", "HEAD"), git_value(
        "rev-parse", "--abbrev-ref", "HEAD"
    )


def freeze(config_path: Path) -> None:
    config_path = config_path.resolve()
    config = load_yaml(config_path)["freeze"]
    current_commit, branch = require_clean_worktree()
    paths = {
        key: ROOT / config[key]
        for key in [
            "official_release_manifest", "official_release_audit",
            "phase_e1_manifest", "phase_e2_manifest",
            "g3p_confirmatory_decision", "g3p_final_decision",
        ]
    }
    evidence = {key: load_json(path) for key, path in paths.items()}
    release = evidence["official_release_manifest"]
    audit = evidence["official_release_audit"]
    e1 = evidence["phase_e1_manifest"]
    e2 = evidence["phase_e2_manifest"]
    g3p_confirmatory = evidence["g3p_confirmatory_decision"]
    g3p_final = evidence["g3p_final_decision"]
    checks: list[dict] = []

    def add(check: str, passed: bool, detail: str) -> None:
        checks.append({
            "check": check, "status": "PASS" if passed else "FAIL",
            "detail": detail,
        })

    add("official_release_pass", release.get("status") == "PASS", release.get("status", ""))
    add("historical_release_audit_pass",
        audit.get("status") == "PASS" and int(audit.get("failures", -1)) == 0,
        f"status={audit.get('status')}, failures={audit.get('failures')}")
    add("release_test_not_used",
        release.get("test_window_used_for_generation_or_selection") is False,
        "Phase-D generation and selection excluded test")
    add("e1_test_not_used", e1.get("test_window_used_for_metrics_or_tuning") is False,
        "E1 excluded test")
    add("e1_not_used_for_tuning",
        e1.get("validation_used_for_generator_selection_or_tuning") is False,
        "E1 was post-freeze descriptive validation")
    add("e2_complete", e2.get("status") == "COMPLETE", e2.get("status", ""))
    add("e2_test_not_used", e2.get("test_used") is False, "E2 excluded test")
    add("e2_no_tuning", e2.get("selection_or_tuning_performed") is False,
        "E2 was descriptive characterization")
    add("g3p_confirmatory_pass", g3p_confirmatory.get("status") == "PASS",
        g3p_confirmatory.get("status", ""))
    add("g3p_final_rejected",
        g3p_final.get("status") == "FAIL"
        and g3p_final.get("release_authorized") is False,
        f"status={g3p_final.get('status')}, authorized={g3p_final.get('release_authorized')}")
    add("recommender_test_unopened", config["recommender_test_status"] == "unopened",
        config["recommender_test_status"])
    add("protocol_e1_matches_release", e1.get("protocol") == release.get("protocol"),
        "E1/Phase-D protocol")
    add("protocol_e2_matches_release", e2.get("protocol") == release.get("protocol"),
        "E2/Phase-D protocol")

    expected_variants = config["official_variants"]
    release_variants = {
        artifact["variant"]: artifact["label"]
        for artifact in release["artifacts"] if artifact["variant"] != "real_training"
    }
    add("official_variants_registered",
        all(release_variants.get(key) == label for key, label in expected_variants.items()),
        json.dumps(expected_variants, sort_keys=True))
    artifact_failures = []
    for artifact in release["artifacts"]:
        path = Path(artifact["path"])
        if not path.exists() or file_sha256(path) != artifact["file_sha256"]:
            artifact_failures.append(str(path))
    add("official_artifact_hashes_unchanged", not artifact_failures,
        f"artifacts={len(release['artifacts'])}, failures={len(artifact_failures)}")

    table = pd.DataFrame(checks)
    failures = table[table.status == "FAIL"]
    output = ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "generator_freeze_checks.csv", index=False)
    decision = {
        "freeze_name": config["name"],
        "status": "PASS" if failures.empty else "FAIL",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {"commit": current_commit, "branch": branch},
        "official_release": {
            "name": release["release_name"], "commit": release["git"]["commit"],
            "manifest_sha256": file_sha256(paths["official_release_manifest"]),
            "audit_sha256": file_sha256(paths["official_release_audit"]),
        },
        "official_variants": expected_variants,
        "rejected_candidates": config["rejected_candidates"],
        "g3p_result": {
            "confirmatory_status": g3p_confirmatory["status"],
            "final_status": g3p_final["status"],
            "release_authorized": g3p_final["release_authorized"],
            "reason": config["rejected_candidates"]["G3-P"],
        },
        "evidence": {
            key: {"path": str(path), "sha256": file_sha256(path)}
            for key, path in paths.items()
        },
        "test_window_used": False,
        "recommender_experiments_authorized": failures.empty,
        "checks": len(checks), "failures": len(failures),
    }
    (output / "generator_freeze_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2), flush=True)
    if not failures.empty:
        print(failures.to_string(index=False), flush=True)
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze the final B2B generators before recommender evaluation"
    )
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_generator_freeze.yaml"),
    )
    args = parser.parse_args()
    freeze(args.config)


if __name__ == "__main__":
    main()
