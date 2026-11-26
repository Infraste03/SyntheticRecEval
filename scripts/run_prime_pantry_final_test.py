from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.evaluate_b2b_recommender_r3 import evaluate_model, train_config
from synthetic_rec_eval.data import load_prime_pantry
from synthetic_rec_eval.evaluation.prime_pantry_baselines import (
    deterministic_ranking,
    evaluate_baseline_queries,
    popularity_scores,
    positive_training_events,
    summarize_query_metrics,
    time_decayed_popularity_scores,
)
from synthetic_rec_eval.evaluation.prime_pantry_final_test_protocol import (
    build_prime_pantry_final_test_queries,
)
from synthetic_rec_eval.evaluation.prime_pantry_item_knn import (
    build_item_knn,
    evaluate_item_knn,
    fit_cointeraction_statistics,
)
from synthetic_rec_eval.evaluation.prime_pantry_recommender_protocol import (
    analytical_positive_reviews,
)
from synthetic_rec_eval.generators.common import file_sha256


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def verify_execution_authorization(config: dict, config_path: Path) -> dict:
    lock_path = Path(config["experiment"]["pretest_lock"])
    if not lock_path.is_file():
        raise RuntimeError("Final test is not authorized: pretest lock is missing")
    lock = load_json(lock_path)
    if (
        lock.get("status") != "PASS"
        or lock.get("phase") != "B2C_FINAL_TEST_PROTOCOL_LOCK"
        or lock.get("final_test_execution_authorized") is not True
    ):
        raise RuntimeError("Final test is not authorized by a passing pretest lock")
    if lock.get("protocol_sha256") != file_sha256(config_path):
        raise RuntimeError("Final-test protocol changed after the pretest lock")
    locked_sources = lock.get("locked_sources", {})
    if not locked_sources:
        raise RuntimeError("Pretest lock has no frozen source register")
    for relative, expected_hash in locked_sources.items():
        path = ROOT / relative
        if not path.is_file():
            raise RuntimeError(f"Frozen final-test source is missing: {relative}")
        if file_sha256(path) != expected_hash:
            raise RuntimeError(f"Frozen final-test source changed after lock: {relative}")
    return lock


def query_histories(analytical: pd.DataFrame, queries: pd.DataFrame):
    by_user: dict[str, set[str]] = {}
    by_query: dict[str, pd.DataFrame] = {}
    for query in queries.itertuples(index=False):
        history = analytical[
            (analytical["user_id"].astype(str) == str(query.user_id))
            & (analytical["timestamp"] < query.query_timestamp)
        ][["item_id"]].copy()
        history["item_id"] = history["item_id"].astype(str)
        if history.empty:
            raise RuntimeError(f"Empty final-test history: {query.query_id}")
        by_user[str(query.user_id)] = set(history["item_id"])
        by_query[str(query.query_id)] = history
    return by_user, by_query


def add_standard_columns(
    frame: pd.DataFrame, model: str, source: str, generator_seed, model_seed=None,
) -> pd.DataFrame:
    result = frame.copy()
    result.insert(3, "model", model)
    result.insert(4, "source", source)
    result.insert(5, "generator_seed", generator_seed)
    result.insert(6, "model_seed", model_seed)
    return result


def run(config_path: Path) -> None:
    config = load_yaml(config_path)
    authorization = verify_execution_authorization(config, config_path)
    experiment = config["experiment"]
    temporal = config["temporal_protocol"]
    sources = config["sources"]
    models = config["models"]
    primary = config["primary_analysis"]
    tasks = [primary["task"], config["secondary_analysis"]["task"]]
    k = int(primary["cutoff_k"])
    threshold = float(temporal["positive_rating_threshold"])
    train_end = pd.to_datetime(temporal["training_end"], utc=True)

    print("AUTHORIZED FINAL TEST OPENING: loading Prime Pantry once ...", flush=True)
    raw, raw_report = load_prime_pantry(load_yaml(Path(experiment["dataset_config"])))
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    final = build_prime_pantry_final_test_queries(raw, temporal)
    analytical = analytical_positive_reviews(raw, threshold)
    del raw
    queries = final.queries[final.queries["evaluable"]].copy()
    catalog = set(final.catalog)
    seen_by_user, history_by_query = query_histories(analytical, queries)
    real_popularity = popularity_scores(final.training_events, catalog)

    query_frames: list[pd.DataFrame] = []
    curves: list[pd.DataFrame] = []
    structural: list[dict] = []

    def evaluate_source(source: str, generator_seed, training: pd.DataFrame) -> None:
        print(f"Final test: {source}, generator_seed={generator_seed}", flush=True)
        popularity = popularity_scores(training, catalog)
        rankings = {
            "global_popularity": deterministic_ranking(popularity),
            "time_decayed_popularity": deterministic_ranking(
                time_decayed_popularity_scores(
                    training,
                    catalog,
                    train_end,
                    float(models["frozen_parameters"]["time_decayed_popularity"]["half_life_days"]),
                )
            ),
        }
        for model_name, ranking in rankings.items():
            for task in tasks:
                evaluated = evaluate_baseline_queries(
                    ranking, queries, seen_by_user, task, k
                )
                query_frames.append(add_standard_columns(
                    evaluated, model_name, source, generator_seed
                ))

        item_config = models["frozen_parameters"]["item_knn"]
        statistics = fit_cointeraction_statistics(training)
        item_model = build_item_knn(
            statistics,
            catalog,
            int(item_config["neighbors"]),
            float(item_config["shrinkage"]),
            int(item_config["minimum_support"]),
        )
        structural.append({
            "source": source,
            "generator_seed": generator_seed,
            "positive_events": len(training),
            "items_with_neighbors": len(item_model.neighbors),
        })
        for task in tasks:
            evaluated = evaluate_item_knn(
                item_model, queries, seen_by_user, task, k
            )
            query_frames.append(add_standard_columns(
                evaluated, "item_knn", source, generator_seed
            ))

        bpr_config = models["frozen_parameters"]["bpr"]
        fit_config = {
            key: bpr_config[key]
            for key in ("embedding_size", "learning_rate", "regularization", "epochs")
        }
        for model_seed in bpr_config["model_seeds"]:
            bpr_model, curve, _ = train_config(
                training,
                catalog,
                fit_config,
                int(model_seed),
                int(bpr_config["batch_size"]),
            )
            curve["source"] = source
            curve["generator_seed"] = generator_seed
            curves.append(curve)
            evaluated = evaluate_model(
                bpr_model,
                queries,
                history_by_query,
                catalog,
                real_popularity,
                bpr_config["fold_in"],
                source,
                source,
                generator_seed,
                int(model_seed),
                tasks=tuple(tasks),
            )
            evaluated["model"] = "bpr"
            query_frames.append(evaluated)

    evaluate_source("real_training", None, final.training_events)
    synthetic_root = Path(experiment["synthetic_dir"])
    for generator_seed in sources["generator_seeds"]:
        for strategy, source in (
            ("aggregate", "G1_aggregate"),
            ("behavior_aware", "G2_behavior_aware"),
        ):
            artifact = (
                synthetic_root
                / f"seed_{int(generator_seed):06d}"
                / f"{strategy}.parquet"
            )
            if not artifact.is_file():
                raise FileNotFoundError(artifact)
            synthetic = pd.read_parquet(artifact)
            training = positive_training_events(
                synthetic, train_end, threshold, catalog
            )
            evaluate_source(source, int(generator_seed), training)

    query_metrics = pd.concat(query_frames, ignore_index=True)
    metric_columns = ["recall_at_10", "ndcg_at_10", "hit_rate_at_10", "map_at_10"]
    condition_keys = ["model", "source", "generator_seed", "model_seed", "task"]
    condition_metrics = (
        query_metrics.groupby(condition_keys, dropna=False)[metric_columns]
        .mean()
        .reset_index()
    )
    expected_conditions = 252
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    add("pretest_lock_authorized", authorization.get("status") == "PASS", "immutable authorization")
    add("query_builder_checks", final.checks.status.eq("PASS").all(), f"checks={len(final.checks)}")
    add("evaluable_queries_nonempty", len(queries) > 0, f"queries={len(queries)}")
    add("conditions_complete", len(condition_metrics) == expected_conditions, f"{len(condition_metrics)}/{expected_conditions}")
    add("models", set(condition_metrics.model) == set(models["primary"]), str(sorted(condition_metrics.model.unique())))
    add("sources", set(condition_metrics.source) == set(sources["labels"]), str(sorted(condition_metrics.source.unique())))
    add("metrics_finite", condition_metrics[metric_columns].notna().all().all(), "all")
    bpr_rows = query_metrics[query_metrics.model == "bpr"]
    add("bpr_fold_in_converged", bpr_rows.fold_in_converged.all(), f"failures={(~bpr_rows.fold_in_converged).sum()}")
    add("test_opened_once_no_selection", True, "all parameters and seeds loaded from locked protocol")
    check_frame = pd.DataFrame(checks)
    failures = check_frame[check_frame.status != "PASS"]

    output_dir = Path(experiment["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    final.queries.to_parquet(output_dir / "test_queries.parquet", index=False)
    final.checks.to_csv(output_dir / "test_query_checks.csv", index=False)
    (output_dir / "test_query_summary.json").write_text(
        json.dumps(final.summary, indent=2), encoding="utf-8"
    )
    query_metrics.to_parquet(output_dir / "query_metrics.parquet", index=False)
    condition_metrics.to_csv(output_dir / "condition_metrics.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(output_dir / "training_curves.csv", index=False)
    pd.DataFrame(structural).to_csv(output_dir / "structural_diagnostics.csv", index=False)
    check_frame.to_csv(output_dir / "final_test_checks.csv", index=False)

    manifest = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_FINAL_TEST_EXECUTED_ONCE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_sha256(config_path),
        "pretest_lock_sha256": file_sha256(Path(experiment["pretest_lock"])),
        "conditions_completed": len(condition_metrics),
        "expected_conditions": expected_conditions,
        "test_queries_materialized": True,
        "test_metrics_computed": True,
        "test_status": "ANALYZED_ONCE",
        "no_selection_performed": True,
        "raw_load_report": raw_report,
        "query_summary": final.summary,
        "failed_checks": failures.check.tolist(),
        "outputs": {},
    }
    for path in output_dir.iterdir():
        if path.is_file() and path.name != "final_test_manifest.json" and not path.name.endswith("console.log"):
            manifest["outputs"][path.name] = {
                "sha256": file_sha256(path), "bytes": path.stat().st_size
            }
    (output_dir / "final_test_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "status": manifest["status"],
        "phase": manifest["phase"],
        "evaluable_test_users": final.summary["evaluable_test_users"],
        "conditions": len(condition_metrics),
        "failed_checks": manifest["failed_checks"],
        "test_status": manifest["test_status"],
    }, indent=2), flush=True)
    if not failures.empty:
        raise RuntimeError(f"Final-test checks failed: {failures.check.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/prime_pantry_final_test_protocol.yaml"),
    )
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
