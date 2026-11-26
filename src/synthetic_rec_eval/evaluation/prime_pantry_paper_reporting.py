from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from synthetic_rec_eval.evaluation.paper_reporting import require_columns, sha256


MODELS = ["global_popularity", "time_decayed_popularity", "item_knn", "bpr"]
SOURCES = ["real_training", "G1_aggregate", "G2_behavior_aware"]
PRIMARY_METRICS = ["ndcg_at_10", "recall_at_10"]

DISPLAY_MODEL = {
    "global_popularity": "GlobalPop",
    "time_decayed_popularity": "DecayPop",
    "item_knn": "Item-kNN",
    "bpr": "BPR",
}
DISPLAY_SOURCE = {
    "real_training": "Real",
    "G1_aggregate": "G1",
    "G2_behavior_aware": "G2",
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen {label}: {path}")
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(f"Frozen {label} hash mismatch: {path}")


def verify_b2c_freeze(base: Path) -> dict[str, int]:
    final_test = base / "final_test"
    analysis = final_test / "analysis"
    lock_path = base / "final_lock" / "b2c_final_lock_decision.json"
    lock = _load_json(lock_path)
    if lock.get("status") != "PASS" or lock.get("failed_checks"):
        raise RuntimeError("B2C final lock is not a clean PASS")
    if lock.get("further_test_execution_authorized") is not False:
        raise RuntimeError("B2C final lock does not seal further test execution")

    frozen = {
        final_test / "final_test_manifest.json": lock["final_test_manifest_sha256"],
        analysis / "final_analysis_manifest.json": lock["final_analysis_manifest_sha256"],
        final_test / "query_metrics.parquet": lock["final_query_metrics_sha256"],
        analysis / "final_hierarchical_bootstrap.csv": lock["final_bootstrap_sha256"],
        analysis / "final_rank_preservation.csv": lock["final_rank_preservation_sha256"],
    }
    for path, expected in frozen.items():
        _require_hash(path, expected, path.name)

    test_manifest = _load_json(final_test / "final_test_manifest.json")
    if test_manifest.get("status") != "PASS":
        raise RuntimeError("B2C final-test manifest is not PASS")
    if test_manifest.get("conditions_completed") != test_manifest.get("expected_conditions"):
        raise RuntimeError("B2C final-test conditions are incomplete")
    if test_manifest.get("no_selection_performed") is not True:
        raise RuntimeError("B2C final-test manifest does not certify no selection")

    analysis_manifest = _load_json(analysis / "final_analysis_manifest.json")
    if analysis_manifest.get("status") != "PASS" or analysis_manifest.get("failed_checks"):
        raise RuntimeError("B2C final analysis is not a clean PASS")
    for name, metadata in analysis_manifest["outputs"].items():
        _require_hash(analysis / name, metadata["sha256"], name)

    check_files = [
        final_test / "final_test_checks.csv",
        final_test / "test_query_checks.csv",
        analysis / "final_analysis_checks.csv",
        base / "final_lock" / "b2c_final_lock_checks.csv",
    ]
    for path in check_files:
        frame = pd.read_csv(path)
        if "status" not in frame or not frame["status"].eq("PASS").all():
            raise RuntimeError(f"A frozen B2C check failed: {path}")
    return {"verified_frozen_files": len(frozen) + len(analysis_manifest["outputs"]), "failed_checks": 0}


def primary_performance(metrics: pd.DataFrame) -> pd.DataFrame:
    required = ["model", "source", "task"]
    required += [f"{metric}_{suffix}" for metric in PRIMARY_METRICS for suffix in ("mean", "std")]
    require_columns(metrics, required, "B2C final_metrics_by_source")
    out = metrics[
        metrics["model"].isin(MODELS)
        & metrics["source"].isin(SOURCES)
        & metrics["task"].eq("repeat_allowed")
    ].copy()
    expected = len(MODELS) * len(SOURCES)
    if len(out) != expected:
        raise RuntimeError(f"Expected {expected} B2C primary performance rows, found {len(out)}")
    out["model_order"] = out["model"].map({value: index for index, value in enumerate(MODELS)})
    out["source_order"] = out["source"].map({value: index for index, value in enumerate(SOURCES)})
    return out.sort_values(["model_order", "source_order"]).drop(columns=["model_order", "source_order"])


def primary_rank_preservation(rank: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        rank,
        ["source", "task", "metric", "spearman_model_rank_correlation",
         "kendall_model_rank_correlation", "best_model_agreement",
         "pairwise_order_agreement", "rank_reversal_count"],
        "B2C final_rank_preservation",
    )
    out = rank[
        rank["source"].isin(SOURCES[1:])
        & rank["task"].eq("repeat_allowed")
        & rank["metric"].isin(PRIMARY_METRICS)
    ].copy()
    if len(out) != 4:
        raise RuntimeError(f"Expected 4 B2C primary rank rows, found {len(out)}")
    return out.sort_values(["metric", "source"])


def primary_bootstrap(bootstrap: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        bootstrap,
        ["model", "task", "metric", "left_source", "right_source", "queries",
         "delta_left_minus_right", "ci95_lower", "ci95_upper", "two_sided_p",
         "holm_adjusted_p", "holm_significant_0_05"],
        "B2C final_hierarchical_bootstrap",
    )
    pairs = {
        ("G1_aggregate", "real_training"),
        ("G2_behavior_aware", "real_training"),
        ("G2_behavior_aware", "G1_aggregate"),
    }
    out = bootstrap[
        bootstrap["model"].isin(MODELS)
        & bootstrap["task"].eq("repeat_allowed")
        & bootstrap["metric"].isin(PRIMARY_METRICS)
    ].copy()
    out = out[out.apply(lambda row: (row.left_source, row.right_source) in pairs, axis=1)]
    expected = len(MODELS) * len(PRIMARY_METRICS) * len(pairs)
    if len(out) != expected:
        raise RuntimeError(f"Expected {expected} B2C primary bootstrap rows, found {len(out)}")
    return out.sort_values(["metric", "model", "left_source", "right_source"])


def validation_test_drift(base: Path, final_metrics: pd.DataFrame) -> pd.DataFrame:
    r1 = pd.read_csv(base / "r1_lock" / "r1_metrics_by_source.csv")
    r2 = pd.read_csv(base / "r2_lock" / "r2_metrics_by_source.csv")
    r3 = pd.read_csv(base / "r3_lock" / "r3_metrics_by_source.csv")
    validation = {
        "global_popularity": float(r1.query("model == 'global_popularity' and source == 'real_training' and task == 'repeat_allowed'").iloc[0].ndcg_at_10_mean),
        "time_decayed_popularity": float(r1.query("model == 'time_decayed_popularity' and source == 'real_training' and task == 'repeat_allowed'").iloc[0].ndcg_at_10_mean),
        "item_knn": float(r2.query("source == 'real_training' and task == 'repeat_allowed'").iloc[0].ndcg_at_10_mean),
        "bpr": float(r3.query("source == 'real_training' and task == 'repeat_allowed'").iloc[0].ndcg_at_10_mean),
    }
    final = primary_performance(final_metrics)
    final = final[final["source"].eq("real_training")].set_index("model")
    rows = pd.DataFrame({
        "model": MODELS,
        "validation_ndcg_at_10": [validation[model] for model in MODELS],
        "test_ndcg_at_10": [float(final.loc[model, "ndcg_at_10_mean"]) for model in MODELS],
    })
    rows["test_minus_validation"] = rows["test_ndcg_at_10"] - rows["validation_ndcg_at_10"]
    rows["validation_rank"] = rows["validation_ndcg_at_10"].rank(method="min", ascending=False).astype(int)
    rows["test_rank"] = rows["test_ndcg_at_10"].rank(method="min", ascending=False).astype(int)
    return rows
