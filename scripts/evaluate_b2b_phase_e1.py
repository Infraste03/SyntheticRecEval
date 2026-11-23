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

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation.temporal_pairs import (
    basket_known_pair_metrics, basket_known_pair_metrics_by_size,
    fit_known_pairs_by_user_support,
)
from synthetic_rec_eval.generators.common import file_sha256


METRIC_COLUMNS = [
    "any_known_pair_rate_all_baskets",
    "any_known_pair_rate_multi_item",
    "any_known_pair_rate_pair_eligible",
    "known_pair_occurrence_rate",
    "training_catalog_item_rate",
]
SIZE_METRIC_COLUMNS = ["baskets", *METRIC_COLUMNS]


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
    half_width = critical * float(numeric.std(ddof=1)) / math.sqrt(len(numeric))
    return mean, half_width


def validate_protocol(protocol: dict) -> None:
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    validation_start = pd.to_datetime(protocol["validation_start"], utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    test_start = pd.to_datetime(protocol["test_start"], utc=True)
    test_end = pd.to_datetime(protocol["test_end"], utc=True)
    if not train_end < validation_start <= validation_end < test_start <= test_end:
        raise ValueError("E1 windows must be ordered and non-overlapping")


def verify_phase_d(config: dict) -> tuple[dict, Path]:
    analysis = config["analysis"]
    manifest_path = ROOT / analysis["phase_d_manifest"]
    audit_path = ROOT / analysis["phase_d_audit"]
    if not manifest_path.exists() or not audit_path.exists():
        raise FileNotFoundError("Phase-D manifest and audit are required before E1")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS" or audit.get("status") != "PASS":
        raise RuntimeError("Phase-D release is not frozen with PASS status")
    if int(audit.get("failures", -1)) != 0:
        raise RuntimeError("Phase-D audit contains failures")
    if manifest["protocol"] != config["protocol"]:
        raise ValueError("E1 temporal protocol differs from the Phase-D release")
    return manifest, manifest_path


def evaluate(config_path: Path) -> None:
    config = load_yaml(config_path)
    validate_protocol(config["protocol"])
    phase_d, phase_d_manifest_path = verify_phase_d(config)
    analysis = config["analysis"]
    supports = list(map(int, analysis["pair_min_user_support"]))
    if supports != [1, 2]:
        raise ValueError("E1 predeclares pair_min_user_support as exactly [1, 2]")
    raw_strata = analysis["basket_size_strata"]
    expected_strata = {
        "small_2_3": [2, 3],
        "medium_4_10": [4, 10],
        "large_11_plus": [11, None],
    }
    if raw_strata != expected_strata:
        raise ValueError(f"E1 basket-size strata changed: {raw_strata}")
    strata = {
        label: (int(bounds[0]), None if bounds[1] is None else int(bounds[1]))
        for label, bounds in raw_strata.items()
    }
    dataset_config_path = ROOT / analysis["dataset_config"]
    events, load_report = load_b2b(load_yaml(dataset_config_path))
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    protocol = config["protocol"]
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    validation_start = pd.to_datetime(protocol["validation_start"], utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    training = events[events.timestamp <= train_end].copy()
    validation = events[
        (events.timestamp >= validation_start)
        & (events.timestamp <= validation_end)
    ].copy()
    if training.empty or validation.empty:
        raise ValueError("E1 requires non-empty training and validation windows")
    training = training.drop_duplicates(["order_id", "item_id"], keep="first")
    validation = validation.drop_duplicates(["order_id", "item_id"], keep="first")
    train_users = set(training.user_id.astype(str))
    returning_validation = validation[
        validation.user_id.astype(str).isin(train_users)
    ].copy()

    print("Fitting known unordered item pairs on real training only ...", flush=True)
    pair_sets, training_catalog = fit_known_pairs_by_user_support(training)
    real_rows = []
    real_size_rows = []
    real_cohorts = {
        "validation_all_users": validation,
        "validation_returning_users": returning_validation,
    }
    for cohort, frame in real_cohorts.items():
        for support in supports:
            real_rows.append({
                "source": "real_validation", "cohort": cohort,
                "min_user_support": support,
                **basket_known_pair_metrics(
                    frame, pair_sets[support], training_catalog
                ),
            })
            for stratum, values in basket_known_pair_metrics_by_size(
                frame, pair_sets[support], training_catalog, strata
            ).items():
                real_size_rows.append({
                    "source": "real_validation", "cohort": cohort,
                    "min_user_support": support, "basket_size_stratum": stratum,
                    **values,
                })
    real_metrics = pd.DataFrame(real_rows)
    real_size_metrics = pd.DataFrame(real_size_rows)

    artifacts = [
        item for item in phase_d["artifacts"]
        if item["variant"] != "real_training"
    ]
    synthetic_rows = []
    synthetic_size_rows = []
    for index, artifact in enumerate(artifacts, start=1):
        path = Path(artifact["path"])
        if not path.exists():
            raise FileNotFoundError(path)
        if file_sha256(path) != artifact["file_sha256"]:
            raise RuntimeError(f"Phase-D artifact hash changed: {path}")
        print(
            f"[{index}/{len(artifacts)}] Evaluating {artifact['label']} "
            f"seed={artifact['seed']}", flush=True,
        )
        frame = pd.read_parquet(
            path, columns=["order_id", "user_id", "item_id", "timestamp"]
        )
        for support in supports:
            synthetic_rows.append({
                "source": "synthetic_training_release",
                "variant": artifact["variant"], "label": artifact["label"],
                "seed": int(artifact["seed"]),
                "cohort": "synthetic_training_population",
                "min_user_support": support,
                **basket_known_pair_metrics(
                    frame, pair_sets[support], training_catalog
                ),
            })
            for stratum, values in basket_known_pair_metrics_by_size(
                frame, pair_sets[support], training_catalog, strata
            ).items():
                synthetic_size_rows.append({
                    "source": "synthetic_training_release",
                    "variant": artifact["variant"], "label": artifact["label"],
                    "seed": int(artifact["seed"]),
                    "cohort": "synthetic_training_population",
                    "min_user_support": support, "basket_size_stratum": stratum,
                    **values,
                })
    synthetic_metrics = pd.DataFrame(synthetic_rows)
    synthetic_size_metrics = pd.DataFrame(synthetic_size_rows)

    primary_cohort = analysis["primary_real_cohort"]
    reference = real_metrics[real_metrics.cohort == primary_cohort].set_index(
        "min_user_support"
    )
    all_user_reference = real_metrics[
        real_metrics.cohort == "validation_all_users"
    ].set_index("min_user_support")
    summary_rows = []
    for (variant, label, support), group in synthetic_metrics.groupby(
        ["variant", "label", "min_user_support"], sort=False
    ):
        for metric in METRIC_COLUMNS:
            mean, half_width = mean_ci95(group[metric])
            real_value = float(reference.loc[support, metric])
            real_all_value = float(all_user_reference.loc[support, metric])
            summary_rows.append({
                "variant": variant, "label": label,
                "min_user_support": int(support),
                "metric": metric, "n_seeds": int(group.seed.nunique()),
                "real_reference_cohort": primary_cohort,
                "real_validation_primary": real_value,
                "real_validation_all_users": real_all_value,
                "synthetic_mean": mean,
                "synthetic_std": float(group[metric].std(ddof=1)),
                "synthetic_ci95_half_width": half_width,
                "synthetic_minus_real": mean - real_value,
                "absolute_difference": abs(mean - real_value),
                "synthetic_minus_real_all_users": mean - real_all_value,
                "absolute_difference_all_users": abs(mean - real_all_value),
            })
    summary = pd.DataFrame(summary_rows)

    primary_size_reference = real_size_metrics[
        real_size_metrics.cohort == primary_cohort
    ].set_index(["min_user_support", "basket_size_stratum"])
    all_size_reference = real_size_metrics[
        real_size_metrics.cohort == "validation_all_users"
    ].set_index(["min_user_support", "basket_size_stratum"])
    size_summary_rows = []
    for (variant, label, support, stratum), group in synthetic_size_metrics.groupby(
        ["variant", "label", "min_user_support", "basket_size_stratum"],
        sort=False,
    ):
        for metric in SIZE_METRIC_COLUMNS:
            mean, half_width = mean_ci95(group[metric])
            key = (support, stratum)
            real_value = float(primary_size_reference.loc[key, metric])
            real_all_value = float(all_size_reference.loc[key, metric])
            size_summary_rows.append({
                "variant": variant, "label": label,
                "min_user_support": int(support),
                "basket_size_stratum": stratum,
                "metric": metric, "n_seeds": int(group.seed.nunique()),
                "real_reference_cohort": primary_cohort,
                "real_validation_primary": real_value,
                "real_validation_all_users": real_all_value,
                "synthetic_mean": mean,
                "synthetic_std": float(group[metric].std(ddof=1)),
                "synthetic_ci95_half_width": half_width,
                "synthetic_minus_real": mean - real_value,
                "absolute_difference": abs(mean - real_value),
            })
    size_summary = pd.DataFrame(size_summary_rows)

    primary_metric = size_summary[
        size_summary.metric == "any_known_pair_rate_multi_item"
    ].copy()
    basket_counts = size_summary[size_summary.metric == "baskets"].copy()
    basket_counts = basket_counts.rename(columns={
        "real_validation_primary": "real_baskets",
        "synthetic_mean": "synthetic_baskets_mean",
        "synthetic_std": "synthetic_baskets_std",
    })[[
        "variant", "label", "min_user_support", "basket_size_stratum",
        "real_baskets", "synthetic_baskets_mean", "synthetic_baskets_std",
    ]]
    primary_metric = primary_metric.merge(
        basket_counts,
        on=["variant", "label", "min_user_support", "basket_size_stratum"],
        how="left", validate="one_to_one",
    )
    primary_metric["closeness_rank"] = primary_metric.groupby(
        ["min_user_support", "basket_size_stratum"]
    ).absolute_difference.rank(method="min")
    stability = primary_metric[[
        "min_user_support", "basket_size_stratum", "label", "n_seeds",
        "real_baskets", "synthetic_baskets_mean", "synthetic_baskets_std",
        "real_validation_primary", "synthetic_mean", "synthetic_std",
        "synthetic_ci95_half_width", "synthetic_minus_real",
        "absolute_difference", "closeness_rank",
    ]].copy()
    stability["closest_to_real"] = stability.closeness_rank.eq(1.0)

    output = ROOT / analysis["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    real_metrics.to_csv(output / "e1_real_validation.csv", index=False)
    real_size_metrics.to_csv(output / "e1_real_validation_by_size.csv", index=False)
    synthetic_metrics.to_csv(output / "e1_synthetic_by_seed.csv", index=False)
    synthetic_size_metrics.to_csv(
        output / "e1_synthetic_by_seed_by_size.csv", index=False
    )
    summary.to_csv(output / "e1_comparison_summary.csv", index=False)
    size_summary.to_csv(output / "e1_comparison_by_size.csv", index=False)
    stability.to_csv(output / "e1_size_stability_summary.csv", index=False)
    pd.DataFrame([
        {
            "min_user_support": support,
            "known_training_pairs": len(pair_sets[support]),
            "training_catalog_items": len(training_catalog),
        }
        for support in supports
    ]).to_csv(output / "e1_pair_reference_summary.csv", index=False)

    manifest = {
        "analysis": analysis["name"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_git_commit": git_commit(),
        "config": {"path": str(config_path), "sha256": file_sha256(config_path)},
        "dataset_config": {
            "path": str(dataset_config_path),
            "sha256": file_sha256(dataset_config_path),
        },
        "phase_d_manifest": {
            "path": str(phase_d_manifest_path),
            "sha256": file_sha256(phase_d_manifest_path),
            "release_git_commit": phase_d["git"]["commit"],
        },
        "protocol": protocol,
        "definitions": {
            "known_pair": (
                "unordered pair of distinct items observed in the same real "
                "training order"
            ),
            "pair_support": "number of distinct real training users",
            "primary_metric": "any_known_pair_rate_multi_item",
            "primary_real_cohort": primary_cohort,
            "basket_size_strata": raw_strata,
            "stability_definition": (
                "rank absolute synthetic-real difference within each pair-support "
                "and basket-size stratum; descriptive, not a tuning gate"
            ),
        },
        "training": {
            "rows": int(len(training)),
            "orders": int(training.order_id.nunique()),
            "users": int(training.user_id.nunique()),
            "items": int(training.item_id.nunique()),
        },
        "validation": {
            "rows_all": int(len(validation)),
            "orders_all": int(validation.order_id.nunique()),
            "users_all": int(validation.user_id.nunique()),
            "rows_returning": int(len(returning_validation)),
            "orders_returning": int(returning_validation.order_id.nunique()),
            "users_returning": int(returning_validation.user_id.nunique()),
        },
        "load_report": load_report,
        "generator_parameters_changed": False,
        "validation_used_for_generator_selection_or_tuning": False,
        "test_window_used_for_metrics_or_tuning": False,
        "interpretation": "post-freeze descriptive temporal structural validation",
    }
    (output / "e1_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"E1 completed: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="E1 temporal validation of B2B basket-pair structure"
    )
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_phase_e1.yaml"),
    )
    args = parser.parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()

