from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.evaluation.phase_c_freeze import (
    paired_privacy_checks,
    paired_utility_checks,
)


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_manifests(root: Path, seeds: list[int], frozen: dict) -> None:
    expected_strength = float(frozen["pooling_strength"])
    expected_max_orders = int(frozen["short_history_max_orders"])
    for seed in seeds:
        path = root / f"seed_{seed:06d}" / "manifest.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing utility manifest: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if float(manifest.get("u2s_pooling_strength")) != expected_strength:
            raise ValueError(f"Unexpected pooling strength in {path}")
        if int(manifest.get("short_history_max_orders")) != expected_max_orders:
            raise ValueError(f"Unexpected short-history threshold in {path}")
        if manifest.get("test_window_used") is not False:
            raise ValueError(f"Leakage guard failed in {path}")


def run(config_path: Path) -> None:
    config = load_yaml(config_path)
    frozen = config["phase_c_freeze"]
    baseline = frozen["baseline_variant"]
    candidate = frozen["candidate_variant"]
    seeds = list(map(int, frozen["utility_seeds"]))
    if len(seeds) < 10 or len(seeds) != len(set(seeds)):
        raise ValueError("Phase-C freeze requires at least 10 unique utility seeds")
    if float(frozen["pooling_strength"]) != 5.0:
        raise ValueError("Frozen pooling_strength must remain 5.0")
    if int(frozen["short_history_max_orders"]) != 5:
        raise ValueError("Frozen short_history_max_orders must remain 5")

    utility_root = Path(frozen["utility_results_dir"])
    membership_root = Path(frozen["membership_results_dir"])
    output = Path(frozen["output_dir"])
    utility_path = utility_root / "confirmatory_all_seeds.csv"
    membership_path = membership_root / "membership_support_folds.csv"
    if not utility_path.exists():
        raise FileNotFoundError(f"Run the utility experiment first: {utility_path}")
    if not membership_path.exists():
        raise FileNotFoundError(f"Missing confirmatory membership audit: {membership_path}")

    validate_manifests(utility_root, seeds, frozen)
    utility = pd.read_csv(utility_path)
    observed_seeds = sorted(map(int, utility.seed.unique()))
    if observed_seeds != sorted(seeds):
        raise ValueError(
            f"Utility seeds do not match frozen protocol: {observed_seeds} != {sorted(seeds)}"
        )
    expected_variants = {baseline, candidate}
    observed_variants = set(utility.variant.unique())
    if observed_variants != expected_variants:
        raise ValueError(
            f"Utility variants do not match frozen protocol: {observed_variants}"
        )

    phase_a = paired_utility_checks(
        utility, "fidelity", frozen["fidelity_tolerances"], baseline, candidate
    )
    phase_b = paired_utility_checks(
        utility, "structure", frozen["structure_tolerances"], baseline, candidate
    )
    membership = pd.read_csv(membership_path)
    privacy_config = frozen["privacy"]
    privacy_metrics = (
        list(privacy_config["primary_metrics"])
        + list(privacy_config.get("descriptive_metrics", []))
    )
    phase_c = paired_privacy_checks(
        membership,
        privacy_config["activity_stratum"],
        privacy_metrics,
        privacy_config["primary_metrics"],
        baseline,
        candidate,
    )

    output.mkdir(parents=True, exist_ok=True)
    phase_a.to_csv(output / "phase_a_fidelity_freeze.csv", index=False)
    phase_b.to_csv(output / "phase_b_structure_freeze.csv", index=False)
    phase_c.to_csv(output / "phase_c_privacy_freeze.csv", index=False)
    combined = pd.concat([phase_a, phase_b, phase_c], ignore_index=True, sort=False)
    combined.to_csv(output / "privacy_utility_tradeoff.csv", index=False)

    gated = combined[combined.status != "REPORT"]
    dimension_status = gated.groupby("dimension").status.apply(
        lambda values: "PASS" if values.eq("PASS").all() else "FAIL"
    ).to_dict()
    overall = "PASS" if all(value == "PASS" for value in dimension_status.values()) else "FAIL"
    decision = {
        "overall_status": overall,
        "dimension_status": dimension_status,
        "frozen_parameters": {
            "min_user_support": int(frozen["min_user_support"]),
            "pooling_strength": float(frozen["pooling_strength"]),
            "short_history_max_orders": int(frozen["short_history_max_orders"]),
            "utility_seeds": seeds,
        },
        "comparison": f"{candidate} versus {baseline}",
        "decision_policy": (
            "All predeclared Phase-A and Phase-B non-inferiority gates and the "
            "two targeted short-history behavioral privacy gates must pass; "
            "item-similarity attacks are reported descriptively."
        ),
        "test_window_used": False,
        "privacy_claim": "empirical_risk_reduction_no_formal_privacy_guarantee",
        "inputs": {
            "config": str(config_path),
            "config_sha256": file_sha256(config_path),
            "utility_metrics": str(utility_path),
            "utility_metrics_sha256": file_sha256(utility_path),
            "membership_folds": str(membership_path),
            "membership_folds_sha256": file_sha256(membership_path),
        },
    }
    (output / "freeze_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print("\nPhase-C freeze decision")
    for dimension, status in dimension_status.items():
        print(f"  {dimension}: {status}")
    print(f"  OVERALL: {overall}")
    print(f"Results: {output}")
    if overall != "PASS":
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the predeclared B2B Phase-C privacy-utility freeze gates"
    )
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_generators.yaml"),
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
