from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.evaluation.behavioral_tables import (
    COHORT_ORDER_BOUNDS,
    behavioral_metrics_by_cohort,
    popularity_comparison_metrics,
)
from synthetic_rec_eval.generators.common import file_sha256


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        text=True, capture_output=True,
    )
    return result.stdout.strip()


def mean_ci95(values: pd.Series) -> tuple[float, float]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return math.nan, math.nan
    mean = float(numeric.mean())
    if len(numeric) == 1:
        return mean, math.nan
    critical = 2.262 if len(numeric) == 10 else 1.96
    return mean, critical * float(numeric.std(ddof=1)) / math.sqrt(len(numeric))


def validate_config(config: dict) -> dict[str, tuple[int, int | None]]:
    protocol = config["protocol"]
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    validation_start = pd.to_datetime(protocol["validation_start"], utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    test_start = pd.to_datetime(protocol["test_start"], utc=True)
    test_end = pd.to_datetime(protocol["test_end"], utc=True)
    if not train_end < validation_start <= validation_end < test_start <= test_end:
        raise ValueError("E2 windows must be ordered and non-overlapping")
    raw = config["analysis"]["cohorts"]
    expected = {
        label: [minimum, maximum]
        for label, (minimum, maximum) in COHORT_ORDER_BOUNDS.items()
    }
    if raw != expected:
        raise ValueError(f"E2 cohort definitions changed: {raw}")
    if config["analysis"]["recent_windows_days"] != [90, 365]:
        raise ValueError("E2 recent-activity windows must remain [90, 365]")
    popularity_identity = config["analysis"]["popularity_identity"]
    expected_identity = {
        "top_fractions": [0.01, 0.05, 0.10],
        "real_frequency_thresholds": [2, 5, 10],
        "weighted_spearman_weights": "real_interaction_count",
    }
    if popularity_identity != expected_identity:
        raise ValueError(
            f"E2 popularity-identity definitions changed: {popularity_identity}"
        )
    return {
        label: (int(values[0]), None if values[1] is None else int(values[1]))
        for label, values in raw.items()
    }


def verify_phase_d(config: dict) -> tuple[dict, Path, Path]:
    analysis = config["analysis"]
    manifest_path = ROOT / analysis["phase_d_manifest"]
    audit_path = ROOT / analysis["phase_d_audit"]
    phase_d_config_path = ROOT / analysis["phase_d_config"]
    for path in [manifest_path, audit_path, phase_d_config_path]:
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    phase_d_config = load_yaml(phase_d_config_path)
    if manifest.get("status") != "PASS" or audit.get("status") != "PASS":
        raise RuntimeError("Phase-D release and audit must both have PASS status")
    if int(audit.get("failures", -1)) != 0:
        raise RuntimeError("Phase-D audit contains failures")
    if manifest["protocol"] != config["protocol"]:
        raise ValueError("E2 protocol differs from the frozen Phase-D protocol")
    if phase_d_config["protocol"] != config["protocol"]:
        raise ValueError("Current Phase-D config differs from E2 protocol")
    if file_sha256(phase_d_config_path) != manifest["config"]["sha256"]:
        raise RuntimeError("Frozen Phase-D configuration hash changed")
    return manifest, manifest_path, phase_d_config_path


def read_verified_artifact(artifact: dict) -> pd.DataFrame:
    path = Path(artifact["path"])
    if not path.exists():
        raise FileNotFoundError(path)
    if file_sha256(path) != artifact["file_sha256"]:
        raise RuntimeError(f"Frozen Phase-D artifact hash changed: {path}")
    return pd.read_parquet(
        path, columns=["order_id", "user_id", "item_id", "timestamp"]
    )


def evaluate(config_path: Path) -> None:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    bounds = validate_config(config)
    phase_d, phase_d_manifest_path, phase_d_config_path = verify_phase_d(config)
    analysis = config["analysis"]
    cutoff = config["protocol"]["train_end"]
    identity = analysis["popularity_identity"]
    top_fractions = tuple(float(value) for value in identity["top_fractions"])
    frequency_thresholds = tuple(
        int(value) for value in identity["real_frequency_thresholds"]
    )

    real_artifacts = [
        artifact for artifact in phase_d["artifacts"]
        if artifact["variant"] == "real_training"
    ]
    if len(real_artifacts) != 1:
        raise RuntimeError("E2 requires exactly one frozen real-training artifact")
    print("Loading frozen real training reference ...", flush=True)
    real_frame = read_verified_artifact(real_artifacts[0])
    real_catalog = set(real_frame.item_id.astype(str))
    real_metrics, real_popularity = behavioral_metrics_by_cohort(
        real_frame, cutoff, real_catalog, bounds
    )
    real_metrics.insert(0, "source", "real_training")
    real_metrics.insert(1, "variant", "real_training")
    real_metrics.insert(2, "label", "Real")
    real_metrics.insert(3, "seed", pd.NA)
    comparison_targets = popularity_comparison_metrics(
        real_popularity, real_popularity, top_fractions, frequency_thresholds
    )
    comparison_targets.insert(0, "source", "real_training")
    comparison_targets.insert(1, "variant", "real_training")
    comparison_targets.insert(2, "label", "Real")
    comparison_targets.insert(3, "seed", pd.NA)
    real_metrics = pd.concat(
        [real_metrics, comparison_targets], ignore_index=True, sort=False
    )

    synthetic_artifacts = [
        artifact for artifact in phase_d["artifacts"]
        if artifact["variant"] != "real_training"
    ]
    expected_count = len(phase_d["seeds"]) * 3
    if len(synthetic_artifacts) != expected_count:
        raise RuntimeError(
            f"E2 expected {expected_count} frozen synthetic artifacts, "
            f"found {len(synthetic_artifacts)}"
        )
    synthetic_tables = []
    for index, artifact in enumerate(synthetic_artifacts, start=1):
        print(
            f"[{index}/{len(synthetic_artifacts)}] {artifact['label']} "
            f"seed={artifact['seed']}", flush=True,
        )
        frame = read_verified_artifact(artifact)
        metrics, popularity = behavioral_metrics_by_cohort(
            frame, cutoff, real_catalog, bounds
        )
        metrics.insert(0, "source", "synthetic_training_release")
        metrics.insert(1, "variant", artifact["variant"])
        metrics.insert(2, "label", artifact["label"])
        metrics.insert(3, "seed", int(artifact["seed"]))
        popularity_metrics = popularity_comparison_metrics(
            real_popularity, popularity, top_fractions, frequency_thresholds
        )
        popularity_metrics.insert(0, "source", "synthetic_training_release")
        popularity_metrics.insert(1, "variant", artifact["variant"])
        popularity_metrics.insert(2, "label", artifact["label"])
        popularity_metrics.insert(3, "seed", int(artifact["seed"]))
        synthetic_tables.append(pd.concat(
            [metrics, popularity_metrics], ignore_index=True, sort=False
        ))
    synthetic_metrics = pd.concat(synthetic_tables, ignore_index=True)

    reference = real_metrics.set_index(["cohort", "family", "metric"])
    summary_rows = []
    grouped = synthetic_metrics.groupby(
        ["variant", "label", "cohort", "family", "metric"], sort=False
    )
    for (variant, label, cohort, family, metric), group in grouped:
        key = (cohort, family, metric)
        if key not in reference.index:
            raise RuntimeError(f"Synthetic E2 metric lacks real reference: {key}")
        real_value = float(reference.loc[key, "value"])
        mean, half_width = mean_ci95(group.value)
        difference = mean - real_value
        summary_rows.append({
            "variant": variant, "label": label, "cohort": cohort,
            "family": family, "metric": metric,
            "n_seeds": int(group.seed.nunique()), "real": real_value,
            "synthetic_mean": mean,
            "synthetic_std": float(pd.to_numeric(group.value).std(ddof=1)),
            "synthetic_ci95_half_width": half_width,
            "synthetic_minus_real": difference,
            "absolute_difference": abs(difference),
            "relative_absolute_difference": (
                abs(difference) / abs(real_value) if real_value != 0 else math.nan
            ),
        })
    summary = pd.DataFrame(summary_rows)

    output = ROOT / analysis["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    real_metrics.to_csv(output / "e2_real_training_metrics.csv", index=False)
    synthetic_metrics.to_csv(output / "e2_synthetic_by_seed.csv", index=False)
    summary.to_csv(output / "e2_comparison_summary.csv", index=False)
    key_metrics = {
        "users", "orders_per_user_median", "recency_days_median",
        "active_within_365_days_rate", "aggregate_repeat_rate",
        "mean_user_repeat_rate", "std_user_repeat_rate",
        "top_10pct_interaction_share", "item_popularity_gini",
        "item_popularity_js_divergence", "item_popularity_spearman",
        "item_popularity_weighted_spearman",
        "top_1pct_item_overlap_rate", "top_5pct_item_overlap_rate",
        "top_10pct_item_overlap_rate",
        "item_popularity_spearman_real_freq_ge_2",
        "item_popularity_spearman_real_freq_ge_5",
        "item_popularity_spearman_real_freq_ge_10",
    }
    summary[summary.metric.isin(key_metrics)].to_csv(
        output / "e2_key_metrics_summary.csv", index=False
    )

    dataset_config_path = ROOT / analysis["dataset_config"]
    manifest = {
        "analysis": analysis["name"],
        "status": "COMPLETE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_git_commit": git_commit(),
        "config": {"path": str(config_path), "sha256": file_sha256(config_path)},
        "dataset_config": {
            "path": str(dataset_config_path),
            "sha256": file_sha256(dataset_config_path),
        },
        "phase_d": {
            "manifest_path": str(phase_d_manifest_path),
            "manifest_sha256": file_sha256(phase_d_manifest_path),
            "config_path": str(phase_d_config_path),
            "release_git_commit": phase_d["git"]["commit"],
        },
        "protocol": config["protocol"],
        "cohorts": analysis["cohorts"],
        "recent_windows_days": analysis["recent_windows_days"],
        "popularity_identity": analysis["popularity_identity"],
        "definitions": {
            "interaction": "distinct ORDER_ID-ITEM_ID pair",
            "repeat": "item observed for the same user at a strictly later timestamp",
            "recency": "training cutoff minus the user's last training order",
            "popularity_universe": "fixed real-training item catalog including zero counts",
            "top_item_overlap": "exact-k intersection divided by k with stable item-id tie breaking",
            "weighted_spearman": "rank correlation weighted by real-training interaction count",
            "uncertainty": "Student-t 95% CI across ten frozen synthetic seeds",
        },
        "generator_parameters_changed": False,
        "validation_used": False,
        "test_used": False,
        "selection_or_tuning_performed": False,
        "interpretation": "post-freeze descriptive behavioral characterization",
    }
    (output / "e2_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"E2 completed: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="E2 post-freeze behavioral characterization of B2B releases"
    )
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_phase_e2.yaml"),
    )
    args = parser.parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()
