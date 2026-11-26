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


def add_check(rows: list[dict], name: str, passed: bool, detail: str) -> None:
    rows.append({
        "check": name, "status": "PASS" if passed else "FAIL", "detail": detail
    })


def run(config_path: str | Path) -> None:
    config_file = Path(config_path)
    config = load_yaml(config_file)
    experiment = config["experiment"]
    refinement = config["refinement"]
    selection = config["selection"]
    if experiment.get("test_status") != "sealed":
        raise RuntimeError("R1a requires test_status: sealed")
    if selection.get("source") != "real_training_to_real_validation_only":
        raise RuntimeError("R1a must select exclusively on Real validation")
    if refinement.get("pilot_synthetic_results_already_observed") is not True:
        raise RuntimeError("R1a must disclose that pilot synthetic results were observed")
    if refinement.get("synthetic_results_used_to_define_refinement") is not False:
        raise RuntimeError("Synthetic results may not define the refinement")
    if refinement.get("test_results_observed") is not False:
        raise RuntimeError("R1a cannot proceed after observing test results")

    protocol_path = Path(experiment["protocol_config"])
    protocol_config = load_yaml(protocol_path)
    protocol = protocol_config["protocol"]
    dataset_path = Path(protocol_config["experiment"]["dataset_config"])
    dataset_config = load_yaml(dataset_path)
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    threshold = float(protocol["positive_rating_threshold"])
    k = int(selection["cutoff_k"])

    r0_dir = Path(experiment["r0_dir"])
    lock_path = Path(experiment["r0_lock_decision"])
    lock = load_json(lock_path)
    if lock.get("status") != "PASS" or lock.get("r1_validation_execution_authorized") is not True:
        raise RuntimeError("R0 lock does not authorize R1 validation")
    manifest = load_json(r0_dir / "r0_manifest.json")
    summary = load_json(r0_dir / "r0_summary.json")
    checks = pd.read_csv(r0_dir / "r0_checks.csv")
    current_lock_checks = validate_prime_pantry_r0_lock(
        manifest, summary, checks, r0_dir, file_sha256
    )
    if (current_lock_checks.status != "PASS").any():
        raise RuntimeError("R0 artifacts changed after lock")
    if file_sha256(r0_dir / "r0_manifest.json") != lock["r0_manifest_sha256"]:
        raise RuntimeError("R0 manifest hash differs from the lock")
    if file_sha256(protocol_path) != lock["protocol_config_sha256"]:
        raise RuntimeError("Protocol config differs from the R0 lock")

    pilot_dir = Path(experiment["pilot_dir"])
    pilot_decision_path = pilot_dir / "time_decay_selection_decision.json"
    pilot_candidates_path = pilot_dir / "time_decay_selection_candidates.csv"
    if not pilot_decision_path.is_file() or not pilot_candidates_path.is_file():
        raise FileNotFoundError("R1 pilot selection evidence is missing")
    pilot_decision = load_json(pilot_decision_path)
    pilot_candidates = pd.read_csv(pilot_candidates_path)
    initial_grid = list(map(float, refinement["initial_half_life_days"]))
    observed_grid = pilot_candidates.half_life_days.astype(float).tolist()
    pilot_is_monotone = bool(
        pilot_candidates.ndcg_at_10.diff().dropna().ge(0).all()
    )

    queries = pd.read_parquet(r0_dir / "validation_queries.parquet")
    catalog_frame = pd.read_parquet(r0_dir / "training_positive_catalog.parquet")
    catalog = set(catalog_frame.item_id.astype(str))
    print("Loading Real Prime Pantry training for R1a selection only ...", flush=True)
    raw, raw_report = load_prime_pantry(dataset_config)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    real_source = raw.loc[raw.timestamp <= train_end].copy()
    del raw
    real_training = positive_training_events(real_source, train_end, threshold, catalog)
    seen = real_seen_items(real_training)

    complete_grid = initial_grid + list(map(float, refinement["additional_half_life_days"]))
    if len(complete_grid) != len(set(complete_grid)) or complete_grid != sorted(complete_grid):
        raise ValueError("R1a half-life grid must be unique and increasing")
    candidate_rows = []
    for order, half_life in enumerate(complete_grid):
        ranking = deterministic_ranking(time_decayed_popularity_scores(
            real_training, catalog, train_end, half_life
        ))
        per_query = evaluate_baseline_queries(
            ranking, queries, seen, selection["task"], k
        )
        candidate_rows.append({
            "candidate_order": order,
            "half_life_days": half_life,
            "candidate_stage": "initial" if half_life in initial_grid else "refinement",
            **summarize_query_metrics(per_query, k),
        })
    candidates = pd.DataFrame(candidate_rows)
    selected = select_time_decay(candidates, k)
    selected_half_life = float(selected.half_life_days)

    global_ranking = deterministic_ranking(popularity_scores(real_training, catalog))
    global_metrics = summarize_query_metrics(evaluate_baseline_queries(
        global_ranking, queries, seen, selection["task"], k
    ), k)
    near_no_decay = float(refinement["near_no_decay_anchor_days"])
    selected_is_anchor = selected_half_life == near_no_decay

    check_rows: list[dict] = []
    add_check(check_rows, "r0_lock_passed", lock["status"] == "PASS", str(lock_path))
    add_check(check_rows, "r0_artifacts_unchanged",
              bool((current_lock_checks.status == "PASS").all()),
              f"checks={len(current_lock_checks)}")
    add_check(check_rows, "pilot_real_only_selection",
              pilot_decision.get("selection_source") == selection["source"]
              and pilot_decision.get("synthetic_results_visible_during_selection") is False,
              str(pilot_decision_path))
    add_check(check_rows, "pilot_upper_boundary_confirmed",
              float(pilot_decision.get("selected_half_life_days")) == max(initial_grid),
              f"selected={pilot_decision.get('selected_half_life_days')}")
    add_check(check_rows, "pilot_grid_matches_registration",
              observed_grid == initial_grid,
              f"observed={observed_grid}")
    add_check(check_rows, "pilot_real_ndcg_monotone", pilot_is_monotone,
              "real validation NDCG did not decrease across the initial grid")
    add_check(check_rows, "synthetic_observation_disclosed",
              refinement["pilot_synthetic_results_already_observed"] is True,
              "pilot synthetic outputs were visible before refinement")
    add_check(check_rows, "refinement_reason_real_only",
              refinement["synthetic_results_used_to_define_refinement"] is False,
              refinement["trigger"])
    add_check(check_rows, "test_remains_unobserved",
              refinement["test_results_observed"] is False,
              "no test query or metric path exists in R1a")
    add_check(check_rows, "selection_queries_match_r0",
              len(queries) == lock["validation_queries"],
              f"queries={len(queries)}")
    add_check(check_rows, "selected_candidate_registered",
              selected_half_life in complete_grid,
              f"selected={selected_half_life}")
    add_check(check_rows, "near_no_decay_anchor_registered",
              near_no_decay == max(complete_grid),
              f"anchor={near_no_decay}")
    check_frame = pd.DataFrame(check_rows)
    failures = check_frame[check_frame.status != "PASS"]

    output = Path(experiment["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(output / "r1a_real_selection_candidates.csv", index=False)
    check_frame.to_csv(output / "r1a_checks.csv", index=False)
    decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_R1A_REAL_ONLY_SELECTION_LOCK",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "refinement_trigger": refinement["trigger"],
        "pilot_synthetic_results_already_observed": True,
        "synthetic_results_used_to_define_refinement": False,
        "test_results_observed": False,
        "selection_source": selection["source"],
        "selection_task": selection["task"],
        "primary_metric": selection["primary_metric"],
        "first_tiebreak": selection["first_tiebreak"],
        "final_tiebreak": selection["final_tiebreak"],
        "selected_half_life_days": selected_half_life,
        "selected_is_near_no_decay_anchor": selected_is_anchor,
        "selected_real_validation_recall_at_10": float(selected.recall_at_10),
        "selected_real_validation_ndcg_at_10": float(selected.ndcg_at_10),
        "global_real_validation_recall_at_10": global_metrics["recall_at_10"],
        "global_real_validation_ndcg_at_10": global_metrics["ndcg_at_10"],
        "r0_lock_sha256": file_sha256(lock_path),
        "protocol_config_sha256": file_sha256(protocol_path),
        "selection_config_sha256": file_sha256(config_file),
        "pilot_selection_decision_sha256": file_sha256(pilot_decision_path),
        "pilot_selection_candidates_sha256": file_sha256(pilot_candidates_path),
        "candidate_table_sha256": file_sha256(
            output / "r1a_real_selection_candidates.csv"
        ),
        "test_events_passed_to_analytical_code": False,
        "test_queries_loaded": False,
        "test_metrics_computed": False,
        "test_status": "SEALED_NOT_ANALYZED",
        "r1b_synthetic_evaluation_authorized": failures.empty,
        "failed_checks": failures.check.tolist(),
        "raw_load_report": raw_report,
    }
    decision_path = output / "r1a_selection_lock.json"
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    if not failures.empty:
        raise RuntimeError(f"B2C-R1a checks failed: {failures.check.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refine and lock Prime Pantry DecayPop on Real validation only."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/prime_pantry_recommender_r1_selection.yaml",
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
