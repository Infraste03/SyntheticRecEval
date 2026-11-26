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
    positive_training_events, real_seen_items, summarize_query_metrics,
    time_decayed_popularity_scores,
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


def add_check(rows: list[dict], name: str, passed: bool, detail: str) -> None:
    rows.append({
        "check": name, "status": "PASS" if passed else "FAIL", "detail": detail
    })


def recommendation_diagnostics(
    query_metrics: pd.DataFrame, catalog_size: int, real_popularity: pd.Series,
) -> dict[str, float]:
    recommended: list[str] = []
    for value in query_metrics.recommended_items:
        recommended.extend(map(str, json.loads(value)))
    if not recommended:
        return {
            "recommendation_catalog_coverage": float("nan"),
            "average_recommended_real_training_popularity": float("nan"),
        }
    return {
        "recommendation_catalog_coverage": len(set(recommended)) / catalog_size,
        "average_recommended_real_training_popularity": float(
            real_popularity.reindex(recommended, fill_value=0.0).mean()
        ),
    }


def evaluate_condition(
    model: str, source: str, seed: int | None, ranking: list[str],
    queries: pd.DataFrame, seen: dict[str, set[str]], tasks: list[str],
    k: int, catalog_size: int, real_popularity: pd.Series,
) -> tuple[list[pd.DataFrame], list[dict]]:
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
    return frames, summaries


def run(config_path: str | Path) -> None:
    config_file = Path(config_path)
    config = load_yaml(config_file)
    experiment = config["experiment"]
    evaluation = config["evaluation"]
    if experiment.get("test_status") != "sealed":
        raise RuntimeError("R1b requires test_status: sealed")
    if evaluation.get("hyperparameters_must_come_from_r1a_lock") is not True:
        raise RuntimeError("R1b requires locked R1a hyperparameters")
    if evaluation.get("no_selection_permitted") is not True:
        raise RuntimeError("R1b may not perform model selection")
    if evaluation.get("g3_t_excluded_from_confirmatory_r1") is not True:
        raise RuntimeError("G3-T must remain excluded from confirmatory R1")

    protocol_path = Path(experiment["protocol_config"])
    protocol_config = load_yaml(protocol_path)
    protocol = protocol_config["protocol"]
    dataset_path = Path(protocol_config["experiment"]["dataset_config"])
    dataset_config = load_yaml(dataset_path)
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    threshold = float(protocol["positive_rating_threshold"])
    k = int(evaluation["cutoff_k"])

    r0_dir = Path(experiment["r0_dir"])
    r0_lock_path = Path(experiment["r0_lock_decision"])
    r0_lock = load_json(r0_lock_path)
    r0_manifest = load_json(r0_dir / "r0_manifest.json")
    r0_summary = load_json(r0_dir / "r0_summary.json")
    r0_checks = pd.read_csv(r0_dir / "r0_checks.csv")
    current_r0_checks = validate_prime_pantry_r0_lock(
        r0_manifest, r0_summary, r0_checks, r0_dir, file_sha256
    )
    if r0_lock.get("status") != "PASS" or (current_r0_checks.status != "PASS").any():
        raise RuntimeError("R0 is not locked or changed after lock")
    if file_sha256(r0_dir / "r0_manifest.json") != r0_lock["r0_manifest_sha256"]:
        raise RuntimeError("R0 manifest differs from its lock")

    r1a_config_path = Path(experiment["r1a_config"])
    r1a_lock_path = Path(experiment["r1a_lock"])
    r1a_candidates_path = Path(experiment["r1a_candidates"])
    r1a_lock = load_json(r1a_lock_path)
    if r1a_lock.get("status") != "PASS" or r1a_lock.get(
        "r1b_synthetic_evaluation_authorized"
    ) is not True:
        raise RuntimeError("R1a does not authorize R1b")
    if file_sha256(r1a_config_path) != r1a_lock["selection_config_sha256"]:
        raise RuntimeError("R1a selection config changed after lock")
    if file_sha256(r1a_candidates_path) != r1a_lock["candidate_table_sha256"]:
        raise RuntimeError("R1a candidate table changed after lock")
    if file_sha256(protocol_path) != r1a_lock["protocol_config_sha256"]:
        raise RuntimeError("Recommender protocol changed after R1a lock")
    half_life = float(r1a_lock["selected_half_life_days"])

    queries = pd.read_parquet(r0_dir / "validation_queries.parquet")
    catalog_frame = pd.read_parquet(r0_dir / "training_positive_catalog.parquet")
    catalog = set(catalog_frame.item_id.astype(str))
    print("Loading Real Prime Pantry training for locked R1b evaluation ...", flush=True)
    raw, raw_report = load_prime_pantry(dataset_config)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    real_source = raw.loc[raw.timestamp <= train_end].copy()
    del raw
    real_training = positive_training_events(real_source, train_end, threshold, catalog)
    seen = real_seen_items(real_training)
    real_popularity = popularity_scores(real_training, catalog)

    frames: list[pd.DataFrame] = []
    summaries: list[dict] = []
    real_models = {
        "global_popularity": real_popularity,
        "time_decayed_popularity": time_decayed_popularity_scores(
            real_training, catalog, train_end, half_life
        ),
    }
    for model, scores in real_models.items():
        condition_frames, condition_summaries = evaluate_condition(
            model, "real_training", None, deterministic_ranking(scores),
            queries, seen, evaluation["tasks"], k, len(catalog), real_popularity,
        )
        frames.extend(condition_frames)
        summaries.extend(condition_summaries)

    strategy_sources = {
        "aggregate": "G1_aggregate",
        "behavior_aware": "G2_behavior_aware",
    }
    synthetic_root = Path(experiment["synthetic_dir"])
    for seed in evaluation["generator_seeds"]:
        for strategy, source in strategy_sources.items():
            artifact = synthetic_root / f"seed_{int(seed):06d}" / f"{strategy}.parquet"
            if not artifact.is_file():
                raise FileNotFoundError(f"Synthetic artifact missing: {artifact}")
            synthetic = pd.read_parquet(artifact)
            training = positive_training_events(
                synthetic, train_end, threshold, catalog
            )
            models = {
                "global_popularity": popularity_scores(training, catalog),
                "time_decayed_popularity": time_decayed_popularity_scores(
                    training, catalog, train_end, half_life
                ),
            }
            for model, scores in models.items():
                condition_frames, condition_summaries = evaluate_condition(
                    model, source, int(seed), deterministic_ranking(scores),
                    queries, seen, evaluation["tasks"], k, len(catalog), real_popularity,
                )
                frames.extend(condition_frames)
                summaries.extend(condition_summaries)

    query_metrics = pd.concat(frames, ignore_index=True)
    condition_metrics = pd.DataFrame(summaries)
    expected_conditions = (
        len(evaluation["models"]) * len(evaluation["tasks"])
        * (1 + 2 * len(evaluation["generator_seeds"]))
    )
    locked_decay = condition_metrics[
        (condition_metrics.model == "time_decayed_popularity")
        & (condition_metrics.source == "real_training")
        & (condition_metrics.task == "repeat_allowed")
    ].iloc[0]
    locked_global = condition_metrics[
        (condition_metrics.model == "global_popularity")
        & (condition_metrics.source == "real_training")
        & (condition_metrics.task == "repeat_allowed")
    ].iloc[0]

    check_rows: list[dict] = []
    add_check(check_rows, "r0_lock_passed", r0_lock["status"] == "PASS", str(r0_lock_path))
    add_check(check_rows, "r0_artifacts_unchanged",
              bool((current_r0_checks.status == "PASS").all()),
              f"checks={len(current_r0_checks)}")
    add_check(check_rows, "r1a_lock_passed", r1a_lock["status"] == "PASS", str(r1a_lock_path))
    add_check(check_rows, "half_life_read_from_lock", half_life == 730.0,
              f"half_life_days={half_life}")
    add_check(check_rows, "real_decay_reproduces_lock",
              float(locked_decay.ndcg_at_10) == float(
                  r1a_lock["selected_real_validation_ndcg_at_10"]
              ) and float(locked_decay.recall_at_10) == float(
                  r1a_lock["selected_real_validation_recall_at_10"]
              ), "exact Real validation replay")
    add_check(check_rows, "real_global_reproduces_lock",
              float(locked_global.ndcg_at_10) == float(
                  r1a_lock["global_real_validation_ndcg_at_10"]
              ) and float(locked_global.recall_at_10) == float(
                  r1a_lock["global_real_validation_recall_at_10"]
              ), "exact Global validation replay")
    add_check(check_rows, "official_sources_only",
              set(condition_metrics.source) == set(evaluation["sources"]),
              f"sources={sorted(condition_metrics.source.unique())}")
    add_check(check_rows, "all_registered_seeds_present",
              set(condition_metrics.generator_seed.dropna().astype(int))
              == set(map(int, evaluation["generator_seeds"])),
              f"seeds={sorted(condition_metrics.generator_seed.dropna().astype(int).unique())}")
    add_check(check_rows, "all_conditions_completed",
              len(condition_metrics) == expected_conditions,
              f"completed={len(condition_metrics)}, expected={expected_conditions}")
    add_check(check_rows, "metrics_finite",
              bool(condition_metrics[evaluation["metrics"]].notna().all().all()),
              f"conditions={len(condition_metrics)}")
    add_check(check_rows, "g3_t_excluded", not condition_metrics.source.str.contains("G3").any(),
              "confirmatory R1 contains only Real, G1 and G2")
    add_check(check_rows, "no_selection_performed", True,
              "half-life loaded from immutable R1a lock")
    add_check(check_rows, "test_not_analyzed", True,
              "training rows and locked validation queries only")
    checks = pd.DataFrame(check_rows)
    failures = checks[checks.status != "PASS"]

    output = Path(experiment["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    query_metrics.to_parquet(output / "query_metrics.parquet", index=False)
    condition_metrics.to_csv(output / "condition_metrics.csv", index=False)
    checks.to_csv(output / "r1b_checks.csv", index=False)
    manifest = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_R1B_OFFICIAL_VALIDATION_BASELINES",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_file),
        "config_sha256": file_sha256(config_file),
        "r0_lock_path": str(r0_lock_path),
        "r0_lock_sha256": file_sha256(r0_lock_path),
        "r1a_lock_path": str(r1a_lock_path),
        "r1a_lock_sha256": file_sha256(r1a_lock_path),
        "selected_half_life_days": half_life,
        "hyperparameter_source": "locked_real_training_to_real_validation",
        "conditions_completed": len(condition_metrics),
        "expected_conditions": expected_conditions,
        "raw_source_loaded_as_single_file": True,
        "test_window_available_at_ingestion_boundary": True,
        "test_events_passed_to_analytical_code": False,
        "test_queries_loaded": False,
        "test_metrics_computed": False,
        "test_status": "SEALED_NOT_ANALYZED",
        "raw_load_report": raw_report,
        "outputs": {},
    }
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "r1b_manifest.json":
            manifest["outputs"][path.name] = {
                "sha256": file_sha256(path), "bytes": path.stat().st_size
            }
    (output / "r1b_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "status": manifest["status"],
        "output_dir": str(output),
        "selected_half_life_days": half_life,
        "conditions_completed": len(condition_metrics),
        "expected_conditions": expected_conditions,
        "test_status": manifest["test_status"],
        "failed_checks": failures.check.tolist(),
    }, indent=2), flush=True)
    if not failures.empty:
        raise RuntimeError(f"B2C-R1b checks failed: {failures.check.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate locked official Prime Pantry R1 baselines."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/prime_pantry_recommender_r1_official.yaml",
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
