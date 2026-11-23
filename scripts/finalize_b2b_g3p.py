from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def finalize(config_path: Path) -> None:
    config = load_yaml(config_path)
    experiment = config["experiment"]
    confirmatory_root = ROOT / experiment["confirmatory_output_dir"]
    confirmatory_path = confirmatory_root / "g3p_confirmatory_decision.json"
    if not confirmatory_path.exists():
        raise FileNotFoundError(confirmatory_path)
    confirmatory = json.loads(confirmatory_path.read_text(encoding="utf-8"))

    membership = config["membership_confirmation"]
    membership_path = (
        ROOT / membership["output_dir"] / "membership_g3p_paired_summary.csv"
    )
    if not membership_path.exists():
        raise FileNotFoundError(membership_path)
    results = pd.read_csv(membership_path)
    stratum = membership["activity_stratum"]
    primary = set(membership["primary_metrics"])
    descriptive = set(membership["descriptive_metrics"])
    expected = primary | descriptive
    subset = results[
        (results.activity_stratum == stratum) & results.metric.isin(expected)
    ].copy()
    if set(subset.metric) != expected:
        raise RuntimeError(
            f"Missing G3-P membership metrics: {sorted(expected - set(subset.metric))}"
        )
    tolerance = float(membership["max_primary_auc_increase"])
    subset["is_gate"] = subset.metric.isin(primary)
    subset["tolerance"] = subset.is_gate.map(lambda value: tolerance if value else pd.NA)
    subset["status"] = [
        "PASS" if is_gate and upper <= tolerance
        else "FAIL" if is_gate else "REPORT"
        for is_gate, upper in zip(subset.is_gate, subset.delta_ci95_upper)
    ]
    output = ROOT / membership["final_decision_dir"]
    output.mkdir(parents=True, exist_ok=True)
    subset.to_csv(output / "g3p_membership_decisions.csv", index=False)
    membership_pass = subset[subset.is_gate].status.eq("PASS").all()
    overall = (
        "PASS" if confirmatory.get("status") == "PASS" and membership_pass
        else "FAIL"
    )
    decision = {
        "status": overall,
        "candidate": "G3-P",
        "baseline": "G3-U2S",
        "marginal_popularity_strength": config["generator"][
            "candidate_marginal_popularity_strength"
        ],
        "confirmatory_status": confirmatory.get("status"),
        "membership_status": "PASS" if membership_pass else "FAIL",
        "membership_activity_stratum": stratum,
        "membership_primary_metrics": sorted(primary),
        "max_primary_auc_increase": tolerance,
        "test_used": False,
        "release_authorized": overall == "PASS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "g3p_final_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine G3-P utility/fidelity and membership gates"
    )
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_g3p_pilot.yaml"),
    )
    args = parser.parse_args()
    finalize(args.config)


if __name__ == "__main__":
    main()
