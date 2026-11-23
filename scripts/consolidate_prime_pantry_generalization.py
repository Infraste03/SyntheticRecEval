from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_prime_pantry
from synthetic_rec_eval.evaluation import (
    exact_item_set_history_copy_rate, exact_review_pattern_copy_rate,
    prime_behavior_metrics, prime_pantry_fidelity_metrics, prime_user_profiles,
    profile_distribution_distances, transition_neighbor_hit_rate,
)
from synthetic_rec_eval.generators import PrimePantryGenerator
from synthetic_rec_eval.generators.common import file_sha256
from synthetic_rec_eval.generators.structure import fit_day_transition_neighbors


LABELS = {"aggregate": "G1", "behavior_aware": "G2", "structure_aware": "G3-T"}


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    raise TypeError(type(value).__name__)


def canonical_hash(frame: pd.DataFrame) -> str:
    columns = [
        "user_id", "item_id", "timestamp", "event_id", "basket_id",
        "order_id", "rating", "domain",
    ]
    canonical = frame[columns].copy().sort_values("event_id").reset_index(drop=True)
    canonical["timestamp"] = pd.to_datetime(canonical.timestamp, utc=True).dt.strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )
    for column in columns:
        canonical[column] = canonical[column].astype("string").fillna("<NA>")
    values = pd.util.hash_pandas_object(canonical, index=False).to_numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def mean_ci95(values: pd.Series) -> tuple[float, float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return math.nan, math.nan, math.nan
    mean = float(clean.mean())
    std = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    half = 1.96 * std / math.sqrt(len(clean)) if len(clean) > 1 else 0.0
    return mean, std, half


def exact_counts(left: pd.Series, right: pd.Series) -> bool:
    return left.astype(str).value_counts().sort_index().equals(
        right.astype(str).value_counts().sort_index()
    )


def exact_numeric_counts(left: pd.Series, right: pd.Series) -> bool:
    """Compare numeric marginals without treating 5 and 5.0 as different values."""
    left_counts = pd.to_numeric(left, errors="raise").value_counts().sort_index()
    right_counts = pd.to_numeric(right, errors="raise").value_counts().sort_index()
    left_counts.index = left_counts.index.astype(float)
    right_counts.index = right_counts.index.astype(float)
    return left_counts.equals(right_counts)


def git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(config_path: str) -> None:
    config = load_yaml(config_path)
    settings, protocol = config["consolidation"], config["protocol"]
    generator_config = load_yaml(settings["generator_config"])
    if generator_config["protocol"] != protocol:
        raise ValueError("Consolidation and generator protocols differ")
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)

    print("Loading raw Prime Pantry data ...", flush=True)
    events, load_report = load_prime_pantry(load_yaml(settings["dataset_config"]))
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    training = events.loc[events.timestamp <= train_end].copy()
    if training.empty:
        raise RuntimeError("The training window is empty")
    catalog = set(training.item_id.astype(str))
    real_profiles = prime_user_profiles(training, train_end)
    real_metrics = {
        **prime_pantry_fidelity_metrics(training, train_end),
        **prime_behavior_metrics(training, train_end, catalog),
    }
    relation_model = fit_day_transition_neighbors(training)
    real_metrics["transition_neighbor_hit_rate"] = transition_neighbor_hit_rate(
        training, relation_model
    )

    dedup = training.drop_duplicates(
        ["user_id", "item_id", "rating", "timestamp"], keep="first"
    ).copy()
    sensitivity_rows = []
    for preprocessing, frame in [("raw", training), ("complete_record_deduplication", dedup)]:
        metrics = prime_behavior_metrics(frame, train_end, catalog)
        for metric, value in metrics.items():
            sensitivity_rows.append({
                "preprocessing": preprocessing, "metric": metric, "value": value,
                "primary_value": real_metrics.get(metric, math.nan),
            })
    pd.DataFrame(sensitivity_rows).to_csv(
        output / "b2c_preprocessing_sensitivity.csv", index=False
    )

    check_rows, metric_rows, privacy_rows, artifact_rows = [], [], [], []
    artifacts_root = Path(settings["artifacts_dir"])
    strategies = settings["official_variants"] + settings["exploratory_variants"]
    seeds = [int(seed) for seed in generator_config["experiment"]["seeds"]]
    for seed_index, seed in enumerate(seeds, 1):
        seed_dir = artifacts_root / f"seed_{seed:06d}"
        manifest_path = seed_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"Seed {seed_index}/{len(seeds)}: {seed}", flush=True)
        for strategy in strategies:
            label = LABELS[strategy]
            artifact = seed_dir / f"{strategy}.parquet"
            synthetic = pd.read_parquet(artifact)
            synthetic["timestamp"] = pd.to_datetime(synthetic.timestamp, utc=True)
            checks = {
                "manifest_seed": manifest.get("seed") == seed,
                "manifest_protocol": manifest.get("protocol") == protocol,
                "row_count": len(synthetic) == len(training),
                "user_count": synthetic.user_id.nunique() == training.user_id.nunique(),
                "item_count": synthetic.item_id.nunique() == training.item_id.nunique(),
                "timestamps_within_training": bool((synthetic.timestamp <= train_end).all()),
                "new_user_namespace": not bool(
                    set(synthetic.user_id.astype(str)) & set(training.user_id.astype(str))
                ),
                "unique_event_ids": not synthetic.event_id.duplicated().any(),
                "item_marginal_exact": exact_counts(training.item_id, synthetic.item_id),
                "rating_marginal_exact": exact_numeric_counts(
                    training.rating, synthetic.rating
                ),
                "no_orders": synthetic.order_id.isna().all(),
                "no_baskets": synthetic.basket_id.isna().all(),
                "synthetic_domain": synthetic.domain.eq("prime_pantry_synthetic").all(),
            }
            for name, passed in checks.items():
                check_rows.append({
                    "seed": seed, "variant": label, "strategy": strategy,
                    "official": strategy in settings["official_variants"],
                    "check": name, "status": "PASS" if passed else "FAIL",
                })
            artifact_rows.append({
                "seed": seed, "variant": label, "strategy": strategy,
                "path": str(artifact), "bytes": artifact.stat().st_size,
                "sha256": file_sha256(artifact), "canonical_sha256": canonical_hash(synthetic),
            })
            metrics = {
                **prime_pantry_fidelity_metrics(synthetic, train_end),
                **prime_behavior_metrics(synthetic, train_end, catalog),
                **profile_distribution_distances(
                    real_profiles, prime_user_profiles(synthetic, train_end)
                ),
                "transition_neighbor_hit_rate": transition_neighbor_hit_rate(
                    synthetic, relation_model
                ),
            }
            for metric, value in metrics.items():
                real = real_metrics.get(metric, 0.0 if metric.endswith("_ks") else math.nan)
                metric_rows.append({
                    "seed": seed, "variant": label, "strategy": strategy,
                    "official": strategy in settings["official_variants"],
                    "metric": metric, "real": real, "synthetic": value,
                    "absolute_error": abs(value - real) if not (pd.isna(value) or pd.isna(real)) else math.nan,
                })
            privacy = {
                "exact_review_pattern_copy_rate": exact_review_pattern_copy_rate(
                    training, synthetic
                ),
                "exact_item_set_history_copy_rate": exact_item_set_history_copy_rate(
                    training, synthetic
                ),
            }
            for metric, value in privacy.items():
                privacy_rows.append({
                    "seed": seed, "variant": label, "strategy": strategy,
                    "metric": metric, "value": value,
                    "interpretation": "descriptive_risk_indicator_not_formal_privacy_guarantee",
                })

    checks = pd.DataFrame(check_rows)
    metrics = pd.DataFrame(metric_rows)
    privacy = pd.DataFrame(privacy_rows)
    artifacts = pd.DataFrame(artifact_rows)
    checks.to_csv(output / "b2c_artifact_checks.csv", index=False)
    metrics.to_csv(output / "b2c_metrics_by_seed.csv", index=False)
    privacy.to_csv(output / "b2c_privacy_descriptive_by_seed.csv", index=False)
    artifacts.to_csv(output / "b2c_artifact_manifest.csv", index=False)

    summary_rows = []
    for keys, group in metrics.groupby(["variant", "strategy", "official", "metric"], dropna=False):
        mean, std, ci = mean_ci95(group.synthetic)
        error_mean, error_std, error_ci = mean_ci95(group.absolute_error)
        summary_rows.append({
            "variant": keys[0], "strategy": keys[1], "official": keys[2],
            "metric": keys[3], "n_seeds": len(group), "real": group.real.iloc[0],
            "synthetic_mean": mean, "synthetic_std": std,
            "synthetic_ci95_half_width": ci, "absolute_error_mean": error_mean,
            "absolute_error_std": error_std, "absolute_error_ci95_half_width": error_ci,
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "b2c_metrics_summary.csv", index=False)

    replay_rows = []
    replay_seed = int(settings["replay_seed"])
    for strategy in settings["official_variants"]:
        print(f"Exact replay: {LABELS[strategy]}, seed {replay_seed}", flush=True)
        generated = PrimePantryGenerator(
            strategy=strategy, seed=replay_seed,
            transition_strength=generator_config["generator"].get("transition_strength", 0.7),
        ).fit(training, train_end).generate().events
        existing = pd.read_parquet(
            artifacts_root / f"seed_{replay_seed:06d}" / f"{strategy}.parquet"
        )
        replay_rows.append({
            "variant": LABELS[strategy], "strategy": strategy, "seed": replay_seed,
            "expected_canonical_sha256": canonical_hash(existing),
            "replayed_canonical_sha256": canonical_hash(generated),
            "status": "PASS" if canonical_hash(existing) == canonical_hash(generated) else "FAIL",
        })
    replay = pd.DataFrame(replay_rows)
    replay.to_csv(output / "b2c_exact_replay.csv", index=False)

    diagnostic_metrics = [
        "recency_mean_days", "recency_median_days", "mean_user_rating_std",
        "users_multiple_events_same_day", "activity_recency_spearman",
        "activity_rating_spearman",
    ]
    diagnostics = []
    for metric in diagnostic_metrics:
        selected = summary[summary.metric == metric].set_index("strategy")
        g1 = float(selected.loc["aggregate", "absolute_error_mean"])
        g2 = float(selected.loc["behavior_aware", "absolute_error_mean"])
        diagnostics.append({
            "metric": metric, "g1_absolute_error_mean": g1,
            "g2_absolute_error_mean": g2, "g2_minus_g1": g2 - g1,
            "status": "PASS" if g2 <= g1 else "FAIL",
        })
    diagnostic_frame = pd.DataFrame(diagnostics)
    diagnostic_frame.to_csv(output / "b2c_g2_behavioral_diagnostics.csv", index=False)

    official_failures = checks[(checks.official) & (checks.status == "FAIL")]
    required_files = all(
        (artifacts_root / f"seed_{seed:06d}" / f"{strategy}.parquet").exists()
        for seed in seeds for strategy in strategies
    )
    status = "PASS" if (
        official_failures.empty and (replay.status == "PASS").all()
        and len(seeds) == 10 and required_files
    ) else "FAIL"
    decision = {
        "status": status,
        "release_name": settings["name"],
        "scientific_role": "cross_domain_generalization",
        "official_variants": {"G1": "aggregate", "G2": "behavior_aware"},
        "exploratory_variant": {"G3-T": "review-day transition structure"},
        "g3_t_is_not_basket_g3": True,
        "seeds": seeds,
        "primary_preprocessing": settings["primary_preprocessing"],
        "sensitivity_preprocessing": settings["sensitivity_preprocessing"],
        "positive_interaction_definition": settings["positive_interaction_definition"],
        "test_used_for_generator_fit_or_selection": False,
        "privacy_claim": "descriptive risk indicators only; no formal privacy guarantee",
        "g2_behavioral_diagnostics": diagnostic_frame.to_dict(orient="records"),
        "notes": [
            "Reviews are events, not baskets or orders.",
            "G3-T remains exploratory because Prime Pantry reviews do not expose baskets.",
            "Diagnostic failures do not retroactively tune generators; they are reported.",
        ],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "consolidation_decision.json").write_text(
        json.dumps(decision, indent=2, default=json_default), encoding="utf-8"
    )
    release_manifest = {
        "release": settings["name"], "status": status,
        "generator_config": settings["generator_config"],
        "generator_config_sha256": file_sha256(Path(settings["generator_config"])),
        "consolidation_config": str(config_path),
        "consolidation_config_sha256": file_sha256(Path(config_path)),
        "source_load_report": load_report,
        "training_rows": len(training), "held_out_rows_not_used": len(events) - len(training),
        "git_head": git_value("rev-parse", "HEAD"),
        "git_worktree_clean": git_value("status", "--porcelain") == "",
        "artifacts": artifacts.to_dict(orient="records"),
    }
    (output / "release_manifest.json").write_text(
        json.dumps(release_manifest, indent=2, default=json_default), encoding="utf-8"
    )
    print(json.dumps({
        "status": status, "output_dir": str(output), "seeds": len(seeds),
        "official_invariant_failures": len(official_failures),
        "exact_replay": replay.status.tolist(),
    }, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consolidate Prime Pantry as a cross-domain generalization study."
    )
    parser.add_argument(
        "--config", default="configs/experiments/prime_pantry_generalization.yaml"
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
