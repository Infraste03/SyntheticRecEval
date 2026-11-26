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
    positive_training_events, real_seen_items, summarize_query_metrics,
)
from synthetic_rec_eval.evaluation.prime_pantry_item_knn import (
    build_item_knn, evaluate_item_knn, fit_cointeraction_statistics,
)
from synthetic_rec_eval.generators.common import file_sha256


def load_yaml(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def run(config_path: Path) -> None:
    config = load_yaml(config_path)
    experiment, model_cfg, selection = (
        config["experiment"], config["model"], config["selection"]
    )
    refinement = config.get("refinement")
    if experiment.get("test_status") != "sealed":
        raise RuntimeError("R2a requires test_status: sealed")
    if selection.get("source") != "real_training_to_real_validation_only":
        raise RuntimeError("R2a selection must be Real-only")
    if model_cfg.get("cointeraction_unit") != "user_history_not_basket":
        raise RuntimeError("R2a may not use basket or same-day co-occurrence")
    initial_candidates_path = None
    initial_lock_path = None
    if refinement is not None:
        if refinement.get("synthetic_results_observed") is not False:
            raise RuntimeError("R2a refinement requires synthetic results to remain unseen")
        if refinement.get("test_results_observed") is not False:
            raise RuntimeError("R2a refinement requires test results to remain unseen")
        initial_candidates_path = Path(refinement["initial_candidates"])
        initial_lock_path = Path(refinement["initial_lock"])
        if not initial_candidates_path.is_file() or not initial_lock_path.is_file():
            raise FileNotFoundError("Initial R2a evidence is missing for refinement")
        initial_lock = load_json(initial_lock_path)
        if initial_lock.get("selected_neighbors") != 100 or initial_lock.get(
            "selected_shrinkage"
        ) != 100.0:
            raise RuntimeError("Initial R2a lock does not confirm the boundary trigger")

    r1_lock_path = Path(experiment["r1_lock"])
    r1_lock = load_json(r1_lock_path)
    if r1_lock.get("status") != "PASS" or r1_lock.get(
        "r2_item_knn_validation_authorized"
    ) is not True:
        raise RuntimeError("R1 lock does not authorize R2")

    protocol_path = Path(experiment["protocol_config"])
    protocol_config = load_yaml(protocol_path)
    protocol = protocol_config["protocol"]
    dataset_config = load_yaml(protocol_config["experiment"]["dataset_config"])
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    threshold = float(protocol["positive_rating_threshold"])
    k_eval = int(selection["cutoff_k"])
    r0_dir = Path(experiment["r0_dir"])
    r0_summary = load_json(r0_dir / "r0_summary.json")
    queries = pd.read_parquet(r0_dir / "validation_queries.parquet")
    catalog_frame = pd.read_parquet(r0_dir / "training_positive_catalog.parquet")
    catalog = set(catalog_frame.item_id.astype(str))

    print("Loading Real Prime Pantry training for R2a Item-kNN selection ...", flush=True)
    raw, raw_report = load_prime_pantry(dataset_config)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    real_source = raw.loc[raw.timestamp <= train_end].copy()
    del raw
    training = positive_training_events(real_source, train_end, threshold, catalog)
    history = real_seen_items(training)
    statistics = fit_cointeraction_statistics(training)
    print(
        f"Fitted binary co-interactions: {len(statistics.pair_user_support):,} item pairs",
        flush=True,
    )

    candidate_rows, query_frames = [], []
    order = 0
    for neighbors in selection["neighbors"]:
        for shrinkage in selection["shrinkage"]:
            fitted = build_item_knn(
                statistics, catalog, int(neighbors), float(shrinkage),
                int(selection["minimum_distinct_user_support"]),
            )
            per_query = evaluate_item_knn(
                fitted, queries, history, selection["task"], k_eval
            )
            metrics = summarize_query_metrics(per_query, k_eval)
            candidate_rows.append({
                "candidate_order": order, "neighbors": int(neighbors),
                "shrinkage": float(shrinkage),
                "minimum_distinct_user_support": int(
                    selection["minimum_distinct_user_support"]
                ),
                "items_with_neighbors": len(fitted.neighbors),
                **metrics,
            })
            tagged = per_query.copy()
            tagged.insert(0, "candidate_order", order)
            query_frames.append(tagged)
            order += 1
    candidates = pd.DataFrame(candidate_rows)
    selected = candidates.sort_values(
        ["ndcg_at_10", "recall_at_10", "candidate_order"],
        ascending=[False, False, True], kind="stable",
    ).iloc[0]

    checks = []
    def add(name, passed, detail):
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})
    expected = len(selection["neighbors"]) * len(selection["shrinkage"])
    add("r1_lock_passed", r1_lock["status"] == "PASS", str(r1_lock_path))
    add("selection_real_only", selection["source"] == "real_training_to_real_validation_only",
        selection["source"])
    add("user_history_not_basket", model_cfg["cointeraction_unit"] == "user_history_not_basket",
        model_cfg["cointeraction_unit"])
    add("diagonal_zero", model_cfg["diagonal_similarity"] == "zero",
        model_cfg["diagonal_similarity"])
    add("all_candidates_completed", len(candidates) == expected,
        f"completed={len(candidates)}, expected={expected}")
    expected_queries = int(r0_summary["validation_evaluable_users"])
    add("all_queries_evaluated", bool((candidates.queries == expected_queries).all()),
        f"query_counts={sorted(candidates.queries.unique())}")
    add("metrics_finite", bool(candidates[["recall_at_10", "ndcg_at_10"]].notna().all().all()),
        f"candidates={len(candidates)}")
    add("test_not_analyzed", True, "training rows and locked validation queries only")
    if refinement is not None:
        add("refinement_boundary_trigger_confirmed", True, refinement["trigger"])
        add("synthetic_results_unseen_for_refinement",
            refinement["synthetic_results_observed"] is False,
            "no synthetic Item-kNN result exists")
        add("test_results_unseen_for_refinement",
            refinement["test_results_observed"] is False,
            "test remains sealed")
    check_frame = pd.DataFrame(checks)
    failures = check_frame[check_frame.status != "PASS"]

    output = Path(experiment["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(output / "r2a_selection_candidates.csv", index=False)
    pd.concat(query_frames, ignore_index=True).to_parquet(
        output / "r2a_query_metrics.parquet", index=False
    )
    check_frame.to_csv(output / "r2a_checks.csv", index=False)
    decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": (
            "B2C_R2A_REAL_ONLY_ITEM_KNN_REFINEMENT_LOCK"
            if refinement is not None
            else "B2C_R2A_REAL_ONLY_ITEM_KNN_SELECTION_LOCK"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_source": selection["source"],
        "selection_task": selection["task"],
        "selected_neighbors": int(selected.neighbors),
        "selected_shrinkage": float(selected.shrinkage),
        "selected_minimum_distinct_user_support": int(
            selected.minimum_distinct_user_support
        ),
        "selected_real_validation_recall_at_10": float(selected.recall_at_10),
        "selected_real_validation_ndcg_at_10": float(selected.ndcg_at_10),
        "r1_lock_sha256": file_sha256(r1_lock_path),
        "protocol_config_sha256": file_sha256(protocol_path),
        "selection_config_sha256": file_sha256(config_path),
        "candidate_table_sha256": file_sha256(output / "r2a_selection_candidates.csv"),
        "refinement_trigger": refinement["trigger"] if refinement else None,
        "initial_candidate_table_sha256": (
            file_sha256(initial_candidates_path) if initial_candidates_path else None
        ),
        "initial_lock_sha256": file_sha256(initial_lock_path) if initial_lock_path else None,
        "synthetic_results_visible_during_selection": False,
        "test_results_visible_during_selection": False,
        "test_status": "SEALED_NOT_ANALYZED",
        "r2b_synthetic_evaluation_authorized": failures.empty,
        "failed_checks": failures.check.tolist(),
        "raw_load_report": raw_report,
    }
    (output / "r2a_selection_lock.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2), flush=True)
    if not failures.empty:
        raise RuntimeError(f"R2a checks failed: {failures.check.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select Prime Pantry Item-kNN on Real validation")
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/prime_pantry_recommender_r2_selection.yaml"),
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
