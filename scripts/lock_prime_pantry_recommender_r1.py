from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.generators.common import file_sha256


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def add(rows: list[dict], name: str, passed: bool, detail: str) -> None:
    rows.append({
        "check": name, "status": "PASS" if passed else "FAIL", "detail": detail
    })


def run(r1_dir: Path, r1a_lock_path: Path, output_dir: Path) -> None:
    manifest_path = r1_dir / "r1b_manifest.json"
    checks_path = r1_dir / "r1b_checks.csv"
    conditions_path = r1_dir / "condition_metrics.csv"
    queries_path = r1_dir / "query_metrics.parquet"
    for path in (manifest_path, checks_path, conditions_path, queries_path, r1a_lock_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required R1 artifact not found: {path}")

    manifest = load_json(manifest_path)
    r1a_lock = load_json(r1a_lock_path)
    upstream_checks = pd.read_csv(checks_path)
    conditions = pd.read_csv(conditions_path)
    rows: list[dict] = []
    add(rows, "r1b_manifest_pass", manifest.get("status") == "PASS",
        f"status={manifest.get('status')}")
    add(rows, "r1b_phase_official",
        manifest.get("phase") == "B2C_R1B_OFFICIAL_VALIDATION_BASELINES",
        f"phase={manifest.get('phase')}")
    add(rows, "r1a_lock_pass", r1a_lock.get("status") == "PASS",
        f"status={r1a_lock.get('status')}")
    add(rows, "r1a_lock_hash_matches",
        manifest.get("r1a_lock_sha256") == file_sha256(r1a_lock_path),
        str(r1a_lock_path))
    add(rows, "half_life_locked",
        manifest.get("selected_half_life_days")
        == r1a_lock.get("selected_half_life_days") == 730.0,
        f"half_life={manifest.get('selected_half_life_days')}")
    add(rows, "all_upstream_checks_pass",
        not upstream_checks.empty and bool((upstream_checks.status == "PASS").all()),
        f"failures={int((upstream_checks.status != 'PASS').sum())}")
    add(rows, "conditions_complete",
        len(conditions) == manifest.get("expected_conditions") == 84,
        f"conditions={len(conditions)}")
    add(rows, "official_models_only",
        set(conditions.model) == {"global_popularity", "time_decayed_popularity"},
        f"models={sorted(conditions.model.unique())}")
    add(rows, "official_sources_only",
        set(conditions.source) == {
            "real_training", "G1_aggregate", "G2_behavior_aware"
        }, f"sources={sorted(conditions.source.unique())}")
    add(rows, "registered_tasks_only",
        set(conditions.task) == {"repeat_allowed", "unseen_only"},
        f"tasks={sorted(conditions.task.unique())}")
    add(rows, "registered_seeds_complete",
        set(conditions.generator_seed.dropna().astype(int)) == set(range(2101, 2111)),
        f"seeds={sorted(conditions.generator_seed.dropna().astype(int).unique())}")
    metric_columns = ["recall_at_10", "ndcg_at_10", "hit_rate_at_10", "map_at_10"]
    add(rows, "metrics_finite", bool(conditions[metric_columns].notna().all().all()),
        f"rows={len(conditions)}")
    add(rows, "test_status_honest",
        manifest.get("test_status") == "SEALED_NOT_ANALYZED",
        f"test_status={manifest.get('test_status')}")
    add(rows, "test_excluded",
        manifest.get("test_events_passed_to_analytical_code") is False
        and manifest.get("test_queries_loaded") is False
        and manifest.get("test_metrics_computed") is False,
        "no test events, queries, or metrics entered R1")

    registered_outputs = manifest.get("outputs", {})
    for path in (checks_path, conditions_path, queries_path):
        record = registered_outputs.get(path.name, {})
        add(rows, f"output_hash::{path.name}",
            record.get("sha256") == file_sha256(path),
            f"registered={record.get('sha256')}")

    lock_checks = pd.DataFrame(rows)
    failures = lock_checks[lock_checks.status != "PASS"]
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_checks.to_csv(output_dir / "r1_lock_checks.csv", index=False)

    summary_rows = []
    for keys, group in conditions.groupby(["model", "source", "task"], sort=True):
        model, source, task = keys
        row = {"model": model, "source": source, "task": task, "conditions": len(group)}
        for metric in metric_columns:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_min"] = float(group[metric].min())
            row[f"{metric}_max"] = float(group[metric].max())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "r1_metrics_by_source.csv"
    summary.to_csv(summary_path, index=False)

    real_repeat = conditions[
        (conditions.source == "real_training") & (conditions.task == "repeat_allowed")
    ].set_index("model")
    seed_order_rows = []
    for (source, seed), group in conditions[
        (conditions.source != "real_training") & (conditions.task == "repeat_allowed")
    ].groupby(["source", "generator_seed"]):
        values = group.set_index("model")
        seed_order_rows.append({
            "source": source,
            "generator_seed": int(seed),
            "real_best_model": "time_decayed_popularity",
            "synthetic_best_ndcg_model": (
                "time_decayed_popularity"
                if values.loc["time_decayed_popularity", "ndcg_at_10"]
                > values.loc["global_popularity", "ndcg_at_10"]
                else "global_popularity"
                if values.loc["time_decayed_popularity", "ndcg_at_10"]
                < values.loc["global_popularity", "ndcg_at_10"]
                else "tie"
            ),
            "recall_order": (
                "time_decayed_popularity"
                if values.loc["time_decayed_popularity", "recall_at_10"]
                > values.loc["global_popularity", "recall_at_10"]
                else "global_popularity"
                if values.loc["time_decayed_popularity", "recall_at_10"]
                < values.loc["global_popularity", "recall_at_10"]
                else "tie"
            ),
        })
    order_path = output_dir / "r1_seed_model_order.csv"
    pd.DataFrame(seed_order_rows).to_csv(order_path, index=False)

    decision = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_R1_FINAL_LOCK",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "r1b_manifest_sha256": file_sha256(manifest_path),
        "r1a_lock_sha256": file_sha256(r1a_lock_path),
        "condition_metrics_sha256": file_sha256(conditions_path),
        "query_metrics_sha256": file_sha256(queries_path),
        "metrics_summary_sha256": file_sha256(summary_path),
        "model_order_sha256": file_sha256(order_path),
        "selected_half_life_days": 730.0,
        "real_repeat_allowed_best_ndcg_model": "time_decayed_popularity",
        "real_repeat_allowed_global_ndcg_at_10": float(
            real_repeat.loc["global_popularity", "ndcg_at_10"]
        ),
        "real_repeat_allowed_decay_ndcg_at_10": float(
            real_repeat.loc["time_decayed_popularity", "ndcg_at_10"]
        ),
        "interpretation_status": "descriptive_validation_only_no_inferential_claim",
        "test_status": manifest["test_status"],
        "r2_item_knn_validation_authorized": failures.empty,
        "failed_checks": failures.check.tolist(),
    }
    decision_path = output_dir / "r1_lock_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    if not failures.empty:
        raise RuntimeError(f"B2C-R1 lock failed: {failures.check.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze official Prime Pantry B2C-R1 validation baselines."
    )
    parser.add_argument(
        "--r1-dir", type=Path,
        default=Path("results/recommenders/prime_pantry/v1/r1_official"),
    )
    parser.add_argument(
        "--r1a-lock", type=Path,
        default=Path(
            "results/recommenders/prime_pantry/v1/r1_selection_lock/"
            "r1a_selection_lock.json"
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/recommenders/prime_pantry/v1/r1_lock"),
    )
    args = parser.parse_args()
    run(args.r1_dir, args.r1a_lock, args.output_dir)


if __name__ == "__main__":
    main()
