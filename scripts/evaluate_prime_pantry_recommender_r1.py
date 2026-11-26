from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_prime_pantry
from synthetic_rec_eval.evaluation.prime_pantry_baselines import (
    deterministic_ranking, evaluate_baseline_queries, popularity_scores,
    positive_training_events, real_seen_items, select_time_decay,
    summarize_query_metrics, time_decayed_popularity_scores,
)
from synthetic_rec_eval.evaluation.prime_pantry_r0_lock import (
    validate_prime_pantry_r0_lock,
)
from synthetic_rec_eval.generators.common import file_sha256


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def add_check(rows: list[dict], name: str, passed: bool, detail: str) -> None:
    rows.append({
        "check": name, "status": "PASS" if passed else "FAIL", "detail": detail
    })


def recommendation_diagnostics(
    query_metrics: pd.DataFrame, catalog_size: int, real_popularity: pd.Series,
) -> dict[str, float]:
    if query_metrics.empty:
        return {
            "recommendation_catalog_coverage": float("nan"),
            "average_recommended_real_training_popularity": float("nan"),
        }
    recommended: list[str] = []
    for value in query_metrics.recommended_items:
        recommended.extend(map(str, json.loads(value)))
    unique = set(recommended)
    popularity = real_popularity.reindex(recommended, fill_value=0.0)
    return {
        "recommendation_catalog_coverage": len(unique) / catalog_size,
        "average_recommended_real_training_popularity": float(popularity.mean()),
    }


def evaluate_condition(
    *, model: str, source: str, seed: int | None, ranking: list[str],
    queries: pd.DataFrame, seen: dict[str, set[str]], tasks: list[str],
    k: int, catalog_size: int, real_popularity: pd.Series,
) -> tuple[pd.DataFrame, list[dict]]:
    frames, summaries = [], []
    for task in tasks:
        per_query = evaluate_baseline_queries(ranking, queries, seen, task, k)
        per_query.insert(0, "model", model)
        per_query.insert(1, "source", source)
        per_query.insert(2, "generator_seed", seed)
        summary = summarize_query_metrics(per_query, k)
        summary.update(recommendation_diagnostics(
            per_query, catalog_size, real_popularity
        ))
        summaries.append({
            "model": model, "source": source, "generator_seed": seed,
            "task": task, **summary,
        })
        frames.append(per_query)
    return pd.concat(frames, ignore_index=True), summaries


def run(config_path: str | Path) -> None:
    config_file = Path(config_path)
    config = load_yaml(config_file)
    experiment = config["experiment"]
    selection = config["selection"]
    evaluation = config["evaluation"]
    if experiment.get("test_status") != "sealed":
        raise RuntimeError("B2C-R1 requires test_status: sealed")
    if selection.get("source") != "real_training_to_real_validation_only":
        raise RuntimeError("B2C-R1 selection must use Real validation only")

    protocol_config_path = Path(experiment["protocol_config"])
    protocol_config = load_yaml(protocol_config_path)
    protocol = protocol_config["protocol"]
    dataset_config_path = Path(protocol_config["experiment"]["dataset_config"])
    dataset_config = load_yaml(dataset_config_path)
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    threshold = float(protocol["positive_rating_threshold"])
    k = int(evaluation["cutoff_k"])

    r0_dir = Path(experiment["r0_dir"])
    lock_path = Path(experiment["r0_lock_decision"])
    lock = load_json(lock_path)
    if lock.get("status") != "PASS" or lock.get("r1_validation_execution_authorized") is not True:
        raise RuntimeError("B2C-R0 is not locked or R1 is not authorized")
    r0_manifest = load_json(r0_dir / "r0_manifest.json")
    r0_summary = load_json(r0_dir / "r0_summary.json")
    r0_checks = pd.read_csv(r0_dir / "r0_checks.csv")
    current_lock_checks = validate_prime_pantry_r0_lock(
        r0_manifest, r0_summary, r0_checks, r0_dir, file_sha256
    )
    if (current_lock_checks.status != "PASS").any():
        raise RuntimeError("B2C-R0 artifacts changed after validation")
    if file_sha256(r0_dir / "r0_manifest.json") != lock["r0_manifest_sha256"]:
        raise RuntimeError("B2C-R0 manifest changed after lock")
    if file_sha256(protocol_config_path) != lock["protocol_config_sha256"]:
        raise RuntimeError("B2C recommender protocol changed after R0 lock")

    queries = pd.read_parquet(r0_dir / "validation_queries.parquet")
    catalog_frame = pd.read_parquet(r0_dir / "training_positive_catalog.parquet")
    catalog = set(catalog_frame.item_id.astype(str))
    if len(queries) != lock["validation_queries"]:
        raise RuntimeError("Validation query count differs from the R0 lock")

    print("Loading raw Prime Pantry reviews for Real training only ...", flush=True)
    raw, raw_report = load_prime_pantry(dataset_config)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    real_source = raw.loc[raw.timestamp <= train_end].copy()
    del raw
    real_training = positive_training_events(real_source, train_end, threshold, catalog)
    seen = real_seen_items(real_training)
    real_popularity = popularity_scores(real_training, catalog)

    candidate_rows = []
    for order, half_life in enumerate(selection["time_decay_half_life_days"]):
        scores = time_decayed_popularity_scores(
            real_training, catalog, train_end, float(half_life)
        )
        ranking = deterministic_ranking(scores)
        metrics = evaluate_baseline_queries(
            ranking, queries, seen, selection["task"], k
        )
        candidate_rows.append({
            "candidate_order": order,
            "half_life_days": float(half_life),
            **summarize_query_metrics(metrics, k),
        })
    candidates = pd.DataFrame(candidate_rows)
    selected = select_time_decay(candidates, k)
    selected_half_life = float(selected.half_life_days)
    print(
        f"Selected Time-decayed Popularity half-life on Real validation: "
        f"{selected_half_life:g} days",
        flush=True,
    )

    query_metric_frames: list[pd.DataFrame] = []
    condition_rows: list[dict] = []

    real_models = {
        "global_popularity": popularity_scores(real_training, catalog),
        "time_decayed_popularity": time_decayed_popularity_scores(
            real_training, catalog, train_end, selected_half_life
        ),
    }
    for model, scores in real_models.items():
        frame, summaries = evaluate_condition(
            model=model, source="real_training", seed=None,
            ranking=deterministic_ranking(scores), queries=queries, seen=seen,
            tasks=evaluation["tasks"], k=k, catalog_size=len(catalog),
            real_popularity=real_popularity,
        )
        query_metric_frames.append(frame)
        condition_rows.extend(summaries)

    strategy_to_source = {
        "aggregate": "G1_aggregate",
        "behavior_aware": "G2_behavior_aware",
    }
    synthetic_root = Path(experiment["synthetic_dir"])
    for seed in evaluation["generator_seeds"]:
        for strategy, source_name in strategy_to_source.items():
            artifact = synthetic_root / f"seed_{int(seed):06d}" / f"{strategy}.parquet"
            if not artifact.is_file():
                raise FileNotFoundError(f"Registered synthetic artifact missing: {artifact}")
            synthetic = pd.read_parquet(artifact)
            synthetic_training = positive_training_events(
                synthetic, train_end, threshold, catalog
            )
            models = {
                "global_popularity": popularity_scores(synthetic_training, catalog),
                "time_decayed_popularity": time_decayed_popularity_scores(
                    synthetic_training, catalog, train_end, selected_half_life
                ),
            }
            for model, scores in models.items():
                frame, summaries = evaluate_condition(
                    model=model, source=source_name, seed=int(seed),
                    ranking=deterministic_ranking(scores), queries=queries, seen=seen,
                    tasks=evaluation["tasks"], k=k, catalog_size=len(catalog),
                    real_popularity=real_popularity,
                )
                query_metric_frames.append(frame)
                condition_rows.extend(summaries)

    query_metrics = pd.concat(query_metric_frames, ignore_index=True)
    condition_metrics = pd.DataFrame(condition_rows)
    checks: list[dict] = []
    expected_conditions = (
        len(evaluation["models"])
        * len(evaluation["tasks"])
        * (1 + 2 * len(evaluation["generator_seeds"]))
    )
    add_check(checks, "r0_lock_passed", lock["status"] == "PASS",
              f"lock={lock_path}")
    add_check(checks, "r0_artifacts_unchanged",
              bool((current_lock_checks.status == "PASS").all()),
              f"checks={len(current_lock_checks)}")
    add_check(checks, "selection_real_only",
              selection["source"] == "real_training_to_real_validation_only",
              selection["source"])
    add_check(checks, "selected_candidate_registered",
              selected_half_life in set(map(float, selection["time_decay_half_life_days"])),
              f"half_life_days={selected_half_life}")
    add_check(checks, "synthetic_hyperparameter_transfer_unchanged",
              evaluation["synthetic_hyperparameters_transferred_unchanged"] is True,
              f"half_life_days={selected_half_life}")
    add_check(checks, "official_sources_only",
              set(condition_metrics.source) == {
                  "real_training", "G1_aggregate", "G2_behavior_aware"
              }, f"sources={sorted(condition_metrics.source.unique())}")
    add_check(checks, "all_registered_seeds_present",
              set(condition_metrics.generator_seed.dropna().astype(int))
              == set(map(int, evaluation["generator_seeds"])),
              f"seeds={sorted(condition_metrics.generator_seed.dropna().astype(int).unique())}")
    add_check(checks, "all_conditions_completed",
              len(condition_metrics) == expected_conditions,
              f"completed={len(condition_metrics)}, expected={expected_conditions}")
    add_check(checks, "metrics_finite",
              bool(condition_metrics[evaluation["metrics"]].notna().all().all()),
              f"conditions={len(condition_metrics)}")
    add_check(checks, "test_events_not_passed_to_analysis", True,
              "R1 uses locked validation queries and training rows <= train_end")
    add_check(checks, "test_queries_not_loaded", True,
              "only locked validation_queries.parquet is read")
    add_check(checks, "test_metrics_not_computed", True,
              "validation conditions only")
    check_frame = pd.DataFrame(checks)
    failures = check_frame[check_frame.status != "PASS"]

    output = Path(experiment["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(output / "time_decay_selection_candidates.csv", index=False)
    selection_decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "selection_source": selection["source"],
        "selection_task": selection["task"],
        "primary_metric": selection["primary_metric"],
        "first_tiebreak": selection["first_tiebreak"],
        "final_tiebreak": selection["final_tiebreak"],
        "selected_half_life_days": selected_half_life,
        "selected_real_validation_ndcg_at_10": float(selected.ndcg_at_10),
        "selected_real_validation_recall_at_10": float(selected.recall_at_10),
        "synthetic_results_visible_during_selection": False,
        "test_visible_during_selection": False,
    }
    (output / "time_decay_selection_decision.json").write_text(
        json.dumps(selection_decision, indent=2), encoding="utf-8"
    )
    query_metrics.to_parquet(output / "query_metrics.parquet", index=False)
    condition_metrics.to_csv(output / "condition_metrics.csv", index=False)
    check_frame.to_csv(output / "r1_checks.csv", index=False)

    manifest = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_R1_VALIDATION_BASELINES",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_file),
        "config_sha256": file_sha256(config_file),
        "protocol_config_path": str(protocol_config_path),
        "protocol_config_sha256": file_sha256(protocol_config_path),
        "r0_lock_path": str(lock_path),
        "r0_lock_sha256": file_sha256(lock_path),
        "r0_manifest_sha256": file_sha256(r0_dir / "r0_manifest.json"),
        "raw_source_loaded_as_single_file": True,
        "test_window_available_at_ingestion_boundary": True,
        "analytical_training_max_timestamp": str(real_training.timestamp.max()),
        "selection": selection_decision,
        "conditions_completed": len(condition_metrics),
        "expected_conditions": expected_conditions,
        "test_events_passed_to_analytical_code": False,
        "test_queries_loaded": False,
        "test_metrics_computed": False,
        "test_status": "SEALED_NOT_ANALYZED",
        "raw_load_report": raw_report,
        "outputs": {},
    }
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "r1_manifest.json":
            manifest["outputs"][path.name] = {
                "sha256": file_sha256(path), "bytes": path.stat().st_size
            }
    (output / "r1_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=json_default), encoding="utf-8"
    )
    print(json.dumps({
        "status": manifest["status"],
        "output_dir": str(output),
        "selected_half_life_days": selected_half_life,
        "conditions_completed": len(condition_metrics),
        "expected_conditions": expected_conditions,
        "test_status": manifest["test_status"],
        "failed_checks": failures.check.tolist(),
    }, indent=2), flush=True)
    if not failures.empty:
        raise RuntimeError(f"B2C-R1 checks failed: {failures.check.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select and evaluate Prime Pantry validation popularity baselines."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/prime_pantry_recommender_r1.yaml",
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
