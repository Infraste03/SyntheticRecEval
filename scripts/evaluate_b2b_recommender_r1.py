from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation.recommender_protocol import analytical_order_items
from synthetic_rec_eval.evaluation.recommenders import (
    deterministic_ranking, evaluate_ranking, global_popularity_scores,
    parse_item_set, personal_history_ranking, recency_popularity_scores,
)
from synthetic_rec_eval.generators.common import file_sha256


VARIANT_LABELS = {
    "real_training": "Real", "aggregate": "G1",
    "behavior_aware": "G2", "structure_aware_u2s": "G3-U2S",
}


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def add_check(rows: list[dict], check: str, passed: bool, detail: str) -> None:
    rows.append({
        "check": check, "status": "PASS" if passed else "FAIL", "detail": detail
    })


def histories_for_queries(
    development: pd.DataFrame, queries: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    histories = {}
    user_strings = development.user_id.astype(str)
    for query in queries.itertuples(index=False):
        history = development[
            (user_strings == str(query.user_id))
            & (development.timestamp < query.query_timestamp)
        ].copy()
        if history.empty or not (history.timestamp < query.query_timestamp).all():
            raise RuntimeError(f"Invalid or empty history for query {query.query_id}")
        histories[str(query.query_id)] = history
    return histories


def seen_items_precede_fallback(ranking: list[str], seen_items: set[str]) -> bool:
    positions = {item: index for index, item in enumerate(ranking)}
    seen_positions = [positions[item] for item in seen_items]
    unseen_positions = [
        position for item, position in positions.items() if item not in seen_items
    ]
    return bool(seen_positions) and (
        not unseen_positions or max(seen_positions) < min(unseen_positions)
    )


def score_queries(
    model: str, source: str, variant: str, seed: int | None,
    ranking_by_query: dict[str, list[str]], queries: pd.DataFrame,
    histories: dict[str, pd.DataFrame], catalog: set[str], real_popularity: pd.Series,
    parameter: float | None = None,
) -> pd.DataFrame:
    rows = []
    for query in queries.itertuples(index=False):
        ranking = ranking_by_query[str(query.query_id)]
        history_items = set(histories[str(query.query_id)].item_id.astype(str))
        metrics = evaluate_ranking(
            ranking, pd.Series(query._asdict()), history_items,
            catalog, real_popularity,
        )
        rows.append({
            "query_id": query.query_id, "user_id": query.user_id,
            "cohort": query.cohort, "model": model, "source": source,
            "variant": variant, "generator_seed": seed,
            "parameter": parameter, "target_count": query.in_catalog_target_count,
            "top20_items": json.dumps(ranking[:20], separators=(",", ":")),
            **metrics,
        })
    return pd.DataFrame(rows)


def aggregate_metrics(per_user: pd.DataFrame, catalog_size: int) -> pd.DataFrame:
    metric_columns = [column for column in per_user if (
        column.startswith(("recall_", "ndcg_", "hit_rate_", "map_",
                           "repeat_target_recall_", "novel_target_recall_",
                           "average_recommended_"))
    )]
    rows = []
    keys = ["model", "source", "variant", "generator_seed", "parameter"]
    for values, group in per_user.groupby(keys, dropna=False):
        for cohort in ["all", "orders_1_5", "orders_6_20", "orders_21_plus"]:
            subset = group if cohort == "all" else group[group.cohort == cohort]
            if subset.empty:
                continue
            row = dict(zip(keys, values))
            row.update({"cohort": cohort, "users": len(subset)})
            for metric in metric_columns:
                row[metric] = float(subset[metric].mean())
            recommended = set()
            for value in subset.top20_items:
                recommended.update(json.loads(value))
            row["recommendation_catalog_coverage_at_20"] = (
                len(recommended) / catalog_size
            )
            rows.append(row)
    return pd.DataFrame(rows)


def run(config_path: str) -> None:
    config_file = Path(config_path)
    config = load_yaml(config_file)
    experiment, protocol = config["experiment"], config["protocol"]
    output = Path(experiment["output_dir"])
    r0_dir, r1_dir = output / "r0", output / "r1"
    r1_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []

    r0_manifest_path = r0_dir / "r0_manifest.json"
    if not r0_manifest_path.exists():
        raise FileNotFoundError("Run R0 before R1")
    r0_manifest = json.loads(r0_manifest_path.read_text(encoding="utf-8"))
    add_check(checks, "r0_passed", r0_manifest.get("status") == "PASS", str(r0_manifest_path))
    add_check(checks, "r0_test_not_materialized",
              r0_manifest.get("test_events_materialized") is False, "R0 manifest")
    add_check(checks, "r0_config_hash_matches",
              r0_manifest.get("config_sha256") == file_sha256(config_file),
              r0_manifest.get("config_sha256", "missing"))
    queries = pd.read_parquet(r0_dir / "validation_queries.parquet")
    queries["query_timestamp"] = pd.to_datetime(queries.query_timestamp, utc=True)
    queries = queries[queries.evaluable].copy()
    catalog_frame = pd.read_parquet(r0_dir / "training_catalog.parquet")
    catalog = set(catalog_frame.item_id.astype(str))
    real_popularity = catalog_frame.set_index(
        catalog_frame.item_id.astype(str)
    ).training_interactions.astype(float)
    add_check(checks, "queries_unique", not queries.query_id.duplicated().any(),
              f"queries={len(queries)}")
    add_check(checks, "queries_validation_only", bool(queries.query_timestamp.between(
        pd.to_datetime(protocol["validation_start"], utc=True),
        pd.to_datetime(protocol["validation_end"], utc=True), inclusive="both"
    ).all()), f"max={queries.query_timestamp.max()}")
    add_check(checks, "catalog_nonempty_unique", len(catalog) == len(catalog_frame) > 0,
              f"items={len(catalog)}")

    dataset_config = load_yaml(experiment["dataset_config"])
    raw, _ = load_b2b(dataset_config)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    development = analytical_order_items(raw[raw.timestamp <= validation_end].copy())
    del raw
    histories = histories_for_queries(development, queries)
    add_check(checks, "all_histories_strictly_prequery", all(
        (histories[str(q.query_id)].timestamp < q.query_timestamp).all()
        for q in queries.itertuples(index=False)
    ), f"histories={len(histories)}")
    users_with_fewer_than_10_history_items = sum(
        history.item_id.astype(str).nunique() < 10 for history in histories.values()
    )
    add_check(checks, "test_window_sealed", True,
              "only validation queries loaded; no test query or metric path exists")

    release_dir = Path(experiment["release_dir"])
    release_manifest_path = release_dir / "release_manifest.json"
    release_manifest = json.loads(release_manifest_path.read_text(encoding="utf-8"))
    add_check(checks, "phase_d_release_passed", release_manifest.get("status") == "PASS",
              str(release_manifest_path))
    add_check(checks, "phase_d_test_not_used",
              release_manifest.get("test_window_used_for_generation_or_selection") is False,
              "release manifest")
    expected_seeds = list(map(int, config["sources"]["synthetic_seeds"]))
    artifacts = []
    for artifact in release_manifest["artifacts"]:
        variant = artifact["variant"]
        if variant not in VARIANT_LABELS:
            continue
        if variant == "real_training" or int(artifact["seed"]) in expected_seeds:
            artifacts.append(artifact)
    observed = {
        (item["variant"], item.get("seed")) for item in artifacts
        if item["variant"] != "real_training"
    }
    expected = {
        (variant, seed) for variant in ("aggregate", "behavior_aware", "structure_aware_u2s")
        for seed in expected_seeds
    }
    add_check(checks, "all_registered_synthetic_artifacts_present", observed == expected,
              f"observed={len(observed)}, expected={len(expected)}")

    source_frames = []
    for index, artifact in enumerate(artifacts, 1):
        path = Path(artifact["path"])
        if not path.exists() or file_sha256(path) != artifact["file_sha256"]:
            raise RuntimeError(f"Missing or changed Phase-D artifact: {path}")
        frame = pd.read_parquet(path)
        frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
        variant, seed = artifact["variant"], artifact.get("seed")
        frame_catalog = set(frame.item_id.astype(str))
        if frame_catalog != catalog:
            raise RuntimeError(f"Catalog mismatch for {variant}, seed={seed}")
        if frame.timestamp.max() > pd.to_datetime(protocol["train_end"], utc=True):
            raise RuntimeError(f"Training-cutoff violation for {variant}, seed={seed}")
        source_frames.append((variant, seed, frame))
        print(f"Validated artifact {index}/{len(artifacts)}: {variant}, seed={seed}", flush=True)
    add_check(checks, "all_artifact_hashes_catalogs_and_cutoffs_valid", True,
              f"artifacts={len(source_frames)}")

    per_user_parts = []
    print("Evaluating Personal History Frequency ...", flush=True)
    history_rankings = {
        str(query.query_id): personal_history_ranking(
            histories[str(query.query_id)], catalog, real_popularity
        ) for query in queries.itertuples(index=False)
    }
    add_check(checks, "personal_history_seen_items_precede_fallback", all(
        seen_items_precede_fallback(
            history_rankings[query_id], set(history.item_id.astype(str))
        )
        for query_id, history in histories.items()
    ), f"queries={len(histories)}")
    per_user_parts.append(score_queries(
        "personal_history_frequency", "HistoryOnly", "history_only", None,
        history_rankings, queries, histories, catalog, real_popularity,
    ))

    real_variant = next(
        (variant, seed, frame) for variant, seed, frame in source_frames
        if variant == "real_training"
    )
    half_lives = list(map(float, config["models"]["recency_popularity"]["half_life_days"]))
    selection_rows = []
    for half_life in half_lives:
        scores = recency_popularity_scores(
            real_variant[2], protocol["train_end"], half_life
        )
        ranking = deterministic_ranking(catalog, scores)
        rankings = {str(query.query_id): ranking for query in queries.itertuples(index=False)}
        evaluated = score_queries(
            "recency_popularity", "Real", "real_training", None,
            rankings, queries, histories, catalog, real_popularity, half_life,
        )
        selection_rows.append({
            "half_life_days": half_life,
            "ndcg_at_10": float(evaluated.ndcg_at_10.mean()),
            "recall_at_10": float(evaluated.recall_at_10.mean()),
        })
    selection = pd.DataFrame(selection_rows).sort_values(
        ["ndcg_at_10", "recall_at_10", "half_life_days"],
        ascending=[False, False, True], kind="stable",
    ).reset_index(drop=True)
    selected_half_life = float(selection.iloc[0].half_life_days)
    selection["selected"] = selection.half_life_days.eq(selected_half_life)
    selection.to_csv(r1_dir / "recency_hyperparameter_selection.csv", index=False)
    print(f"Selected Recency-Popularity half-life: {selected_half_life:g} days", flush=True)

    for index, (variant, seed, frame) in enumerate(source_frames, 1):
        label = VARIANT_LABELS[variant]
        print(f"Evaluating source {index}/{len(source_frames)}: {label}, seed={seed}", flush=True)
        popularity_ranking = deterministic_ranking(catalog, global_popularity_scores(frame))
        recency_ranking = deterministic_ranking(
            catalog, recency_popularity_scores(
                frame, protocol["train_end"], selected_half_life
            )
        )
        constant_pop = {
            str(query.query_id): popularity_ranking for query in queries.itertuples(index=False)
        }
        constant_recency = {
            str(query.query_id): recency_ranking for query in queries.itertuples(index=False)
        }
        per_user_parts.append(score_queries(
            "global_popularity", label, variant, seed,
            constant_pop, queries, histories, catalog, real_popularity,
        ))
        per_user_parts.append(score_queries(
            "recency_popularity", label, variant, seed,
            constant_recency, queries, histories, catalog, real_popularity,
            selected_half_life,
        ))

    per_user = pd.concat(per_user_parts, ignore_index=True)
    numeric_metrics = [column for column in per_user if column.startswith(
        ("recall_", "ndcg_", "hit_rate_", "map_", "repeat_target_recall_",
         "novel_target_recall_", "average_recommended_")
    )]
    bounded = [column for column in numeric_metrics if not column.startswith("average_")]
    metrics_in_bounds = all(
        per_user[column].dropna().between(0, 1).all() for column in bounded
    )
    add_check(checks, "all_accuracy_metrics_in_unit_interval", metrics_in_bounds,
              f"metrics={len(bounded)}")
    expected_per_user_rows = len(queries) * (1 + 2 * len(source_frames))
    add_check(checks, "per_user_result_cardinality",
              len(per_user) == expected_per_user_rows,
              f"observed={len(per_user)}, expected={expected_per_user_rows}")
    add_check(checks, "same_validation_users_for_every_condition",
              per_user.groupby(["model", "source", "variant", "generator_seed"], dropna=False)
              .user_id.nunique().eq(len(queries)).all(), f"users={len(queries)}")
    checks_frame = pd.DataFrame(checks)
    if (checks_frame.status == "FAIL").any():
        failures = checks_frame.loc[checks_frame.status == "FAIL", "check"].tolist()
        checks_frame.to_csv(r1_dir / "r1_checks.csv", index=False)
        raise RuntimeError(f"R1 checks failed: {failures}")

    summary = aggregate_metrics(per_user, len(catalog))
    # Catalog coverage is computed from the deterministic top-20 lists.  Store it
    # separately because it is a property of a condition, not an individual user.
    per_user.to_parquet(r1_dir / "validation_metrics_by_user.parquet", index=False)
    summary.to_csv(r1_dir / "validation_metrics_summary.csv", index=False)
    checks_frame.to_csv(r1_dir / "r1_checks.csv", index=False)
    selected = {
        "selection_source": "real_training_to_real_validation",
        "selection_metric": "ndcg_at_10",
        "tiebreaks": ["recall_at_10", "smaller_half_life_days"],
        "personal_history_frequency": {
            "observed_item_order": ["frequency_desc", "recency_desc", "item_id_asc"],
            "unseen_item_fallback": ["real_training_popularity_desc", "item_id_asc"],
        },
        "recency_popularity": {"half_life_days": selected_half_life},
        "transferred_unchanged_to_synthetic_sources": True,
        "test_used": False,
    }
    (r1_dir / "selected_hyperparameters.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )
    manifest = {
        "status": "PASS", "phase": "R1_validation_baselines",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_file), "config_sha256": file_sha256(config_file),
        "r0_manifest_sha256": file_sha256(r0_manifest_path),
        "release_manifest_sha256": file_sha256(release_manifest_path),
        "validation_users": len(queries), "catalog_items": len(catalog),
        "users_with_fewer_than_10_history_items": users_with_fewer_than_10_history_items,
        "source_artifacts": len(source_frames),
        "synthetic_seeds": expected_seeds,
        "models": ["personal_history_frequency", "global_popularity", "recency_popularity"],
        "test_queries_loaded": False, "test_metrics_computed": False,
        "outputs": {},
    }
    for path in sorted(r1_dir.iterdir()):
        if path.is_file() and path.name != "r1_manifest.json":
            manifest["outputs"][path.name] = {
                "sha256": file_sha256(path), "bytes": path.stat().st_size
            }
    (r1_dir / "r1_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=json_default), encoding="utf-8"
    )
    primary = summary[
        (summary.cohort == "all") & summary.generator_seed.isna()
    ][["model", "source", "users", "recall_at_10", "ndcg_at_10", "hit_rate_at_10"]]
    print(json.dumps({
        "status": "PASS", "output_dir": str(r1_dir),
        "validation_users": len(queries), "catalog_items": len(catalog),
        "source_artifacts": len(source_frames),
        "selected_half_life_days": selected_half_life,
        "users_with_fewer_than_10_history_items": users_with_fewer_than_10_history_items,
        "test_status": "SEALED_NOT_EVALUATED",
    }, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate leakage-safe B2B validation baselines (R1)."
    )
    parser.add_argument(
        "--config", default="configs/experiments/b2b_recommender_protocol.yaml"
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
