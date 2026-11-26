from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.generators.common import file_sha256


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def percentile_interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(values, [alpha, 1.0 - alpha])
    return float(lower), float(upper)


def bootstrap_mean(
    values: np.ndarray, rng: np.random.Generator, resamples: int, confidence: float
) -> tuple[float, float, float]:
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Bootstrap values must be a finite non-empty vector")
    draws = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sample = rng.integers(0, len(values), len(values))
        draws[index] = float(values[sample].mean())
    lower, upper = percentile_interval(draws, confidence)
    return lower, upper, float((draws > 0).mean())


def validate_lock(path: Path, expected_phase: str, authorization: str) -> dict:
    lock = load_json(path)
    if lock.get("status") != "PASS" or lock.get("phase") != expected_phase:
        raise RuntimeError(f"Invalid upstream lock: {path}")
    if lock.get("test_status") != "SEALED_NOT_ANALYZED":
        raise RuntimeError(f"Upstream test status is not sealed: {path}")
    if lock.get(authorization) is not True:
        raise RuntimeError(f"Upstream lock does not authorize comparison: {path}")
    return lock


def prepare_pairing(r2: pd.DataFrame, r3: pd.DataFrame, analysis: dict) -> pd.DataFrame:
    metrics = [analysis["primary_metric"], *analysis["secondary_metrics"]]
    keys = ["source", "generator_seed", "task", "query_id"]
    required_r2 = set(keys + metrics)
    required_r3 = set(keys + ["model_seed"] + metrics)
    if missing := sorted(required_r2 - set(r2.columns)):
        raise ValueError(f"R2 query metrics missing columns: {missing}")
    if missing := sorted(required_r3 - set(r3.columns)):
        raise ValueError(f"R3 query metrics missing columns: {missing}")

    if r2.duplicated(keys).any():
        raise RuntimeError("R2 has duplicate query-condition rows")
    if r3.duplicated(keys + ["model_seed"]).any():
        raise RuntimeError("R3 has duplicate query-condition-model rows")

    expected_model_seeds = set(map(int, analysis["bpr_model_seeds"]))
    observed_model_seeds = set(r3["model_seed"].astype(int))
    if observed_model_seeds != expected_model_seeds:
        raise RuntimeError(f"Unexpected BPR model seeds: {sorted(observed_model_seeds)}")
    model_seed_counts = r3.groupby(keys, dropna=False)["model_seed"].nunique()
    if not model_seed_counts.eq(len(expected_model_seeds)).all():
        raise RuntimeError("Not every BPR query-condition has all registered model seeds")

    bpr = r3.groupby(keys, dropna=False)[metrics].mean().reset_index()
    paired = r2[keys + metrics].merge(
        bpr,
        on=keys,
        how="outer",
        validate="one_to_one",
        suffixes=("_item_knn", "_bpr"),
        indicator=True,
    )
    if not paired["_merge"].eq("both").all():
        counts = paired["_merge"].value_counts().to_dict()
        raise RuntimeError(f"R2/R3 query pairing is incomplete: {counts}")
    paired = paired.drop(columns="_merge")
    for metric in metrics:
        paired[f"{metric}_difference"] = (
            paired[f"{metric}_item_knn"] - paired[f"{metric}_bpr"]
        )
    return paired


def condition_gaps(paired: pd.DataFrame, analysis: dict) -> pd.DataFrame:
    rows = []
    metrics = [analysis["primary_metric"], *analysis["secondary_metrics"]]
    group_columns = ["source", "generator_seed", "task"]
    for keys, frame in paired.groupby(group_columns, dropna=False):
        source, generator_seed, task = keys
        for metric in metrics:
            knn = float(frame[f"{metric}_item_knn"].mean())
            bpr = float(frame[f"{metric}_bpr"].mean())
            rows.append(
                {
                    "source": source,
                    "generator_seed": generator_seed,
                    "task": task,
                    "metric": metric,
                    "queries": len(frame),
                    "item_knn_mean": knn,
                    "bpr_mean": bpr,
                    "item_knn_minus_bpr": knn - bpr,
                }
            )
    return pd.DataFrame(rows)


def summarize_gaps(
    paired: pd.DataFrame, gaps: pd.DataFrame, analysis: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bootstrap = analysis["bootstrap"]
    rng = np.random.default_rng(int(bootstrap["seed"]))
    resamples = int(bootstrap["resamples"])
    confidence = float(bootstrap["confidence_level"])
    real_rows = []
    source_rows = []

    for task in [analysis["primary_task"], *analysis["secondary_tasks"]]:
        for metric in [analysis["primary_metric"], *analysis["secondary_metrics"]]:
            real_query = paired[
                (paired["source"] == "real_training") & (paired["task"] == task)
            ][f"{metric}_difference"].to_numpy(dtype=float)
            real_gap = float(real_query.mean())
            lower, upper, probability_positive = bootstrap_mean(
                real_query, rng, resamples, confidence
            )
            real_rows.append(
                {
                    "task": task,
                    "metric": metric,
                    "queries": len(real_query),
                    "item_knn_minus_bpr": real_gap,
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                    "bootstrap_probability_positive": probability_positive,
                }
            )

            for source in ["G1_aggregate", "G2_behavior_aware"]:
                subset = gaps[
                    (gaps["source"] == source)
                    & (gaps["task"] == task)
                    & (gaps["metric"] == metric)
                ].copy()
                values = subset["item_knn_minus_bpr"].to_numpy(dtype=float)
                lower, upper, probability_positive = bootstrap_mean(
                    values, rng, resamples, confidence
                )
                if real_gap == 0:
                    preserved = np.zeros(len(values), dtype=bool)
                else:
                    preserved = np.sign(values) == np.sign(real_gap)
                errors = values - real_gap
                source_rows.append(
                    {
                        "source": source,
                        "task": task,
                        "metric": metric,
                        "generator_seeds": len(values),
                        "real_item_knn_minus_bpr": real_gap,
                        "synthetic_gap_mean": float(values.mean()),
                        "synthetic_gap_std": float(values.std(ddof=1)),
                        "synthetic_gap_ci95_lower": lower,
                        "synthetic_gap_ci95_upper": upper,
                        "bootstrap_probability_synthetic_gap_positive": probability_positive,
                        "ordering_preserved_count": int(preserved.sum()),
                        "ordering_preserved_rate": float(preserved.mean()),
                        "gap_bias_synthetic_minus_real": float(errors.mean()),
                        "gap_mae": float(np.abs(errors).mean()),
                        "gap_rmse": float(np.sqrt(np.mean(errors**2))),
                    }
                )
    return pd.DataFrame(real_rows), pd.DataFrame(source_rows)


def run(config_path: Path) -> None:
    config = load_yaml(config_path)
    experiment = config["experiment"]
    analysis = config["analysis"]
    safeguards = config["safeguards"]
    if experiment["test_status"] != "sealed":
        raise RuntimeError("Comparison requires a sealed test")
    if not all(
        safeguards[key]
        for key in ["no_model_or_hyperparameter_selection", "no_test_loading", "no_test_metrics"]
    ):
        raise RuntimeError("Comparison safeguards are incomplete")
    if analysis["design_stage"] != "post_aggregate_pre_query_level_analysis_plan":
        raise RuntimeError("Analysis timing must be recorded honestly")

    r2_dir = Path(experiment["r2_dir"])
    r3_dir = Path(experiment["r3_dir"])
    r2_lock_path = Path(experiment["r2_lock"])
    r3_lock_path = Path(experiment["r3_lock"])
    validate_lock(r2_lock_path, "B2C_R2_FINAL_LOCK", "r3_bpr_validation_authorized")
    validate_lock(
        r3_lock_path,
        "B2C_R3_FINAL_LOCK",
        "cross_model_validation_analysis_authorized",
    )

    r2_query_path = r2_dir / "query_metrics.parquet"
    r3_query_path = r3_dir / "query_metrics.parquet"
    r2_lock = load_json(r2_lock_path)
    r3_lock = load_json(r3_lock_path)
    if file_sha256(r2_query_path) != r2_lock.get("query_metrics_sha256"):
        raise RuntimeError("R2 query metrics do not match the final R2 lock")
    if file_sha256(r3_query_path) != r3_lock.get("query_metrics_sha256"):
        raise RuntimeError("R3 query metrics do not match the final R3 lock")
    r2 = pd.read_parquet(r2_query_path)
    r3 = pd.read_parquet(r3_query_path)
    paired = prepare_pairing(r2, r3, analysis)
    gaps = condition_gaps(paired, analysis)
    real_summary, source_summary = summarize_gaps(paired, gaps, analysis)

    expected_queries_by_task = {
        str(task): int(count)
        for task, count in analysis["expected_queries_by_task"].items()
    }
    expected_sources = 21
    expected_paired_rows = expected_sources * sum(expected_queries_by_task.values())
    expected_conditions = expected_sources * len(expected_queries_by_task)
    group_sizes = paired.groupby(["source", "generator_seed", "task"], dropna=False).size()
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    add(
        "r2_r3_query_pairing_complete",
        len(paired) == expected_paired_rows,
        f"rows={len(paired)}/{expected_paired_rows}",
    )
    observed_by_task = {
        task: sorted(
            paired[paired["task"] == task]
            .groupby(["source", "generator_seed"], dropna=False)
            .size()
            .unique()
            .tolist()
        )
        for task in expected_queries_by_task
    }
    add(
        "queries_per_condition_by_task",
        all(observed_by_task[task] == [count] for task, count in expected_queries_by_task.items()),
        json.dumps(observed_by_task, sort_keys=True),
    )
    add("condition_count", len(gaps) == expected_conditions * 2, f"rows={len(gaps)}")
    add("sources", set(paired["source"]) == set(analysis["sources"]), str(sorted(paired["source"].unique())))
    add("tasks", set(paired["task"]) == {analysis["primary_task"], *analysis["secondary_tasks"]}, str(sorted(paired["task"].unique())))
    add("metrics_finite", bool(paired.select_dtypes(include=["number"]).drop(columns=["generator_seed"], errors="ignore").notna().all().all()), "paired numeric metrics")
    add("test_not_analyzed", True, "locked validation query metrics only")
    check_frame = pd.DataFrame(checks)
    failures = check_frame[check_frame["status"] != "PASS"]

    output_dir = Path(experiment["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "paired_query_metrics.parquet": paired,
        "condition_algorithm_gaps.csv": gaps,
        "real_paired_bootstrap.csv": real_summary,
        "synthetic_gap_fidelity.csv": source_summary,
        "comparison_checks.csv": check_frame,
    }
    for name, frame in outputs.items():
        path = output_dir / name
        if path.suffix == ".parquet":
            frame.to_parquet(path, index=False)
        else:
            frame.to_csv(path, index=False)

    manifest = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_R2_R3_LOCKED_VALIDATION_COMPARISON",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_design_stage": analysis["design_stage"],
        "config_sha256": file_sha256(config_path),
        "r2_lock_sha256": file_sha256(r2_lock_path),
        "r3_lock_sha256": file_sha256(r3_lock_path),
        "r2_query_metrics_sha256": file_sha256(r2_query_path),
        "r3_query_metrics_sha256": file_sha256(r3_query_path),
        "primary_metric": analysis["primary_metric"],
        "primary_task": analysis["primary_task"],
        "difference_direction": analysis["difference_direction"],
        "bootstrap": analysis["bootstrap"],
        "test_status": "SEALED_NOT_ANALYZED",
        "test_events_passed_to_analytical_code": False,
        "test_queries_loaded": False,
        "test_metrics_computed": False,
        "final_test_authorized": False,
        "failed_checks": failures["check"].tolist(),
        "outputs": {},
    }
    for name in outputs:
        path = output_dir / name
        manifest["outputs"][name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    manifest_path = output_dir / "comparison_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": manifest["status"],
        "paired_rows": len(paired),
        "condition_metric_rows": len(gaps),
        "failed_checks": manifest["failed_checks"],
        "test_status": manifest["test_status"],
    }, indent=2))
    if not failures.empty:
        raise RuntimeError(f"Comparison checks failed: {failures['check'].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/prime_pantry_r2_r3_comparison.yaml"),
    )
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
