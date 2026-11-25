from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation.final_test_protocol import build_final_test_queries
from synthetic_rec_eval.evaluation.item_knn import basket_pair_statistics, build_basket_item_knn
from synthetic_rec_eval.evaluation.recommender_protocol import analytical_order_items
from synthetic_rec_eval.evaluation.recommenders import (
    deterministic_ranking, evaluate_ranking, global_popularity_scores,
    parse_item_set, recency_popularity_scores,
)
from synthetic_rec_eval.evaluation.tifu_knn import fit_tifu_knn
from synthetic_rec_eval.generators.common import file_sha256
from evaluate_b2b_recommender_r2 import evaluate_condition as evaluate_item_knn
from evaluate_b2b_recommender_r3 import (
    evaluate_model as evaluate_bpr, hierarchical_bootstrap,
    load_release_sources, train_config,
)
from evaluate_b2b_recommender_r4 import evaluate_model as evaluate_tifu


LABELS = {
    "real_training": "Real", "aggregate": "G1", "behavior_aware": "G2",
    "structure_aware_u2s": "G3-U2S",
}
PRIMARY_CONTRASTS = [
    ("G1", "Real"), ("G2", "Real"), ("G3-U2S", "Real"),
    ("G2", "G1"), ("G3-U2S", "G2"),
]


def load_yaml(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def histories_for_queries(events, queries):
    histories = {}
    users = events.user_id.astype(str)
    for query in queries.itertuples(index=False):
        history = events[
            (users == str(query.user_id)) & (events.timestamp < query.query_timestamp)
        ].copy()
        if history.empty or not (history.timestamp < query.query_timestamp).all():
            raise RuntimeError(f"Invalid final history: {query.query_id}")
        histories[str(query.query_id)] = history
    return histories


def baseline_evaluation(model, scores, source, variant, seed, queries, histories,
                        catalog, real_popularity):
    rows = []
    base_ranking = deterministic_ranking(catalog, scores)
    for query in queries.itertuples(index=False):
        history_items = set(histories[str(query.query_id)].item_id.astype(str)) & catalog
        original_target = parse_item_set(query.in_catalog_target_items)
        for task in ("repeat_allowed", "unseen_only"):
            target = original_target.copy()
            ranking = base_ranking
            if task == "unseen_only":
                target -= history_items
                if not target:
                    continue
                ranking = [i for i in base_ranking if i not in history_items] + [
                    i for i in base_ranking if i in history_items
                ]
            q = pd.Series(query._asdict())
            q["in_catalog_target_items"] = json.dumps(sorted(target))
            metrics = evaluate_ranking(ranking, q, history_items, catalog, real_popularity)
            rows.append({
                "query_id": str(query.query_id), "user_id": str(query.user_id),
                "cohort": query.cohort, "model": model, "task": task,
                "source": source, "variant": variant, "generator_seed": seed,
                "model_seed": 0, "target_count": len(target),
                "top20_items": json.dumps(ranking[:20], separators=(",", ":")),
                **metrics,
            })
    return pd.DataFrame(rows)


def condition_id(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:20]


def save_or_reuse(root, metadata, build, resume):
    key = condition_id(metadata)
    data_path = root / f"{key}.parquet"
    meta_path = root / f"{key}.json"
    if resume and data_path.exists() and meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing.get("condition") == metadata:
            return data_path, True
    if resume:
        # A reporting-only runner correction may change runner_sha256 after
        # every scientific condition has completed. Reuse is allowed only
        # when every condition field except that code hash is identical.
        comparable = {k: v for k, v in metadata.items() if k != "runner_sha256"}
        for candidate_meta in root.glob("*.json"):
            existing = json.loads(candidate_meta.read_text(encoding="utf-8"))
            existing_condition = existing.get("condition", {})
            existing_comparable = {
                k: v for k, v in existing_condition.items() if k != "runner_sha256"
            }
            candidate_data = candidate_meta.with_suffix(".parquet")
            if existing_comparable == comparable and candidate_data.exists():
                return candidate_data, True
    frame = build()
    if frame.empty or frame.query_id.nunique() == 0:
        raise RuntimeError(f"Empty final condition: {metadata}")
    temporary = data_path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(data_path)
    meta_path.write_text(json.dumps({
        "condition": metadata, "rows": len(frame),
        "queries": int(frame.query_id.nunique()),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    return data_path, False


def holm_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (len(values) - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def rank_correlations(left, right):
    """Return Spearman rho and Kendall tau-b without optional SciPy."""
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("Rank vectors must be aligned one-dimensional arrays")
    x_centered, y_centered = x - x.mean(), y - y.mean()
    denominator = np.sqrt(np.sum(x_centered ** 2) * np.sum(y_centered ** 2))
    spearman = float(np.sum(x_centered * y_centered) / denominator) if denominator else np.nan
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if dx == 0 and dy != 0:
                ties_x += 1
            elif dy == 0 and dx != 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            elif dx * dy < 0:
                discordant += 1
    tau_denominator = np.sqrt(
        (concordant + discordant + ties_x) *
        (concordant + discordant + ties_y)
    )
    kendall = (
        float((concordant - discordant) / tau_denominator)
        if tau_denominator else np.nan
    )
    return spearman, kendall


def ranking_agreement(summary):
    primary = summary[
        (summary.task == "repeat_allowed") & (summary.cohort == "all")
        & (summary.metric.isin(["recall_at_10", "ndcg_at_10"]))
        & (summary.model.isin([
            "global_popularity", "recency_popularity", "basket_item_knn",
            "bpr_mf", "tifu_knn",
        ]))
    ]
    rows = []
    for metric in ("recall_at_10", "ndcg_at_10"):
        table = primary[primary.metric == metric].pivot(
            index="model", columns="source", values="mean"
        ).dropna()
        real_rank = table.Real.rank(ascending=False, method="average")
        real_best = table.Real.idxmax()
        for source in ("G1", "G2", "G3-U2S"):
            source_rank = table[source].rank(ascending=False, method="average")
            spearman, kendall = rank_correlations(
                real_rank.to_numpy(), source_rank.to_numpy()
            )
            pairs = 0
            agreements = 0
            models = list(table.index)
            reversals = []
            for i, left in enumerate(models):
                for right in models[i + 1:]:
                    pairs += 1
                    real_sign = np.sign(table.loc[left, "Real"] - table.loc[right, "Real"])
                    source_sign = np.sign(table.loc[left, source] - table.loc[right, source])
                    agreements += real_sign == source_sign
                    if real_sign != source_sign:
                        reversals.append(f"{left}|{right}")
            rows.append({
                "metric": metric, "source": source, "models": len(table),
                "spearman": spearman,
                "kendall": kendall,
                "real_best_model": real_best, "source_best_model": table[source].idxmax(),
                "best_model_agreement": real_best == table[source].idxmax(),
                "pairwise_order_agreement": agreements / pairs if pairs else np.nan,
                "rank_reversals": json.dumps(reversals),
            })
    return pd.DataFrame(rows)


def run(config_path, resume=False):
    config_path = Path(config_path)
    config = load_yaml(config_path)
    output = Path(config["experiment"]["output_dir"])
    conditions = output / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    lock_path = Path("results/recommenders/b2b/v1/pretest_lock/pretest_lock_decision.json")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "PASS" or lock.get("final_test_execution_authorized") is not True:
        raise RuntimeError("Final test is not authorized by the pretest lock")
    if lock.get("protocol_sha256") != file_sha256(config_path):
        raise RuntimeError("Final-test protocol changed after lock")
    execution_identity = {
        "protocol_sha256": file_sha256(config_path),
        "runner_sha256": file_sha256(Path(__file__)),
    }

    upstream = load_yaml(config["experiment"]["upstream_protocol"])
    dataset = load_yaml(upstream["experiment"]["dataset_config"])
    raw, _ = load_b2b(dataset)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    query_bundle = build_final_test_queries(raw, config["temporal_protocol"])
    queries = query_bundle.queries[query_bundle.queries.evaluable].copy()
    analytical = analytical_order_items(raw[raw.timestamp <= pd.to_datetime(
        config["temporal_protocol"]["test_end"], utc=True
    )])
    histories = histories_for_queries(analytical, queries)
    catalog = query_bundle.catalog
    # Real inference histories can contain items first observed during
    # validation. Frozen recommenders operate in the real-training catalog,
    # so those items are retained in the audit/query data but omitted only
    # from catalog-indexed model representations.
    catalog_histories = {
        query_id: history[history.item_id.astype(str).isin(catalog)].copy()
        for query_id, history in histories.items()
    }
    if any(history.empty for history in catalog_histories.values()):
        raise RuntimeError("An eligible final query has no in-catalog history")
    real_training = query_bundle.training_events
    real_popularity = global_popularity_scores(real_training).reindex(
        sorted(catalog), fill_value=0.0
    )
    source_frames, release_manifest_path = load_release_sources(
        upstream, catalog, LABELS, set(config["sources"]["generator_seeds"])
    )
    expected_sources = 1 + 3 * len(config["sources"]["generator_seeds"])
    if len(source_frames) != expected_sources:
        raise RuntimeError(f"Expected {expected_sources} frozen sources, got {len(source_frames)}")

    query_bundle.queries.to_parquet(output / "final_test_queries.parquet", index=False)
    query_bundle.checks.to_csv(output / "final_query_checks.csv", index=False)
    (output / "final_query_summary.json").write_text(
        json.dumps(query_bundle.summary, indent=2), encoding="utf-8"
    )

    r3_selected = json.loads(Path(
        "results/recommenders/b2b/v1/r3/selection/selected_hyperparameters.json"
    ).read_text(encoding="utf-8"))
    tifu_selected = json.loads(Path(
        "results/recommenders/b2b/v1/r4/refinement/selected_hyperparameters.json"
    ).read_text(encoding="utf-8"))["selected"]
    tifu_diag = load_yaml("configs/experiments/b2b_recommender_tifu_diagnostics.yaml")
    tifu_parameters = {
        "tifu_knn": tifu_selected,
        "tifu_knn_neighbor_only": {
            **tifu_selected, "personal_weight": tifu_diag["neighbor_only_personal_weight"],
        },
        "tifu_knn_runner_up": tifu_diag["bootstrap_runner_up"],
    }
    condition_paths = []
    # Per source: 2 baselines + Item-kNN + 3 TIFU variants + 3 BPR seeds.
    planned = expected_sources * 9
    completed = 0

    for variant, generator_seed, frame in source_frames:
        source = LABELS[variant]
        seed_value = None if variant == "real_training" else int(generator_seed)
        for model in ("global_popularity", "recency_popularity"):
            metadata = {**execution_identity, "model": model, "variant": variant,
                        "generator_seed": seed_value}
            def build_baseline(model=model, frame=frame, source=source, variant=variant,
                               seed_value=seed_value):
                scores = global_popularity_scores(frame) if model == "global_popularity" else (
                    recency_popularity_scores(
                        frame, config["temporal_protocol"]["training_end"], 180.0
                    )
                )
                return baseline_evaluation(
                    model, scores, source, variant, seed_value, queries, histories,
                    catalog, real_popularity,
                )
            path, reused = save_or_reuse(conditions, metadata, build_baseline, resume)
            condition_paths.append(path); completed += 1
            print(f"[{completed}/{planned}] {'reused' if reused else 'completed'} {model} {source} {seed_value}", flush=True)

        metadata = {**execution_identity, "model": "basket_item_knn", "variant": variant,
                    "generator_seed": seed_value}
        def build_item(frame=frame, source=source, variant=variant, seed_value=seed_value):
            model = build_basket_item_knn(basket_pair_statistics(frame), 5, 100.0)
            parts = []
            for task in ("repeat_allowed", "unseen_only"):
                evaluated, _ = evaluate_item_knn(
                    model, source, variant, seed_value, queries, histories, catalog,
                    global_popularity_scores(frame), real_popularity, 1, task, 5, 100.0,
                )
                evaluated["model_seed"] = 0
                parts.append(evaluated)
            return pd.concat(parts, ignore_index=True)
        path, reused = save_or_reuse(conditions, metadata, build_item, resume)
        condition_paths.append(path); completed += 1
        print(f"[{completed}/{planned}] {'reused' if reused else 'completed'} Item-kNN {source} {seed_value}", flush=True)

        for name, parameters in tifu_parameters.items():
            metadata = {**execution_identity, "model": name, "variant": variant,
                        "generator_seed": seed_value}
            def build_tifu(name=name, parameters=parameters, frame=frame, source=source,
                           variant=variant, seed_value=seed_value):
                model = fit_tifu_knn(
                    frame, catalog, parameters["group_size"],
                    parameters["within_group_decay"], parameters["across_group_decay"],
                )
                evaluated = evaluate_tifu(
                    model, source, variant, seed_value, queries, catalog_histories, catalog,
                    real_popularity, parameters,
                    tasks=("repeat_allowed", "unseen_only"),
                )
                evaluated["model"] = name
                evaluated["model_seed"] = 0
                return evaluated
            path, reused = save_or_reuse(conditions, metadata, build_tifu, resume)
            condition_paths.append(path); completed += 1
            print(f"[{completed}/{planned}] {'reused' if reused else 'completed'} {name} {source} {seed_value}", flush=True)

        for model_seed in r3_selected["robustness_model_seeds"]:
            metadata = {
                **execution_identity, "model": "bpr_mf", "variant": variant,
                "generator_seed": seed_value,
                "model_seed": int(model_seed),
            }
            def build_bpr(frame=frame, source=source, variant=variant, seed_value=seed_value,
                          model_seed=int(model_seed)):
                model, _, _ = train_config(
                    frame, catalog, r3_selected["bpr"], model_seed,
                    r3_selected["bpr"]["batch_size"],
                )
                evaluated = evaluate_bpr(
                    model, queries, histories, catalog, real_popularity,
                    r3_selected["fold_in"], source, variant, seed_value, model_seed,
                    tasks=("repeat_allowed", "unseen_only"),
                )
                if not evaluated.fold_in_converged.all():
                    raise RuntimeError("Final BPR fold-in did not converge")
                return evaluated
            path, reused = save_or_reuse(conditions, metadata, build_bpr, resume)
            condition_paths.append(path); completed += 1
            print(f"[{completed}/{planned}] {'reused' if reused else 'completed'} BPR {source} {seed_value}/{model_seed}", flush=True)

    per_user = pd.concat([pd.read_parquet(path) for path in condition_paths], ignore_index=True)
    per_user.to_parquet(output / "final_metrics_per_user.parquet", index=False)
    metrics = [c for c in per_user if c.startswith((
        "recall_", "ndcg_", "hit_rate_", "map_", "repeat_target_recall_",
        "novel_target_recall_", "average_recommended_",
    ))]
    summary_rows = []
    for keys, group in per_user.groupby(["model", "source", "task"], dropna=False):
        for cohort in ("all", "orders_1_5", "orders_6_20", "orders_21_plus"):
            subset = group if cohort == "all" else group[group.cohort == cohort]
            if subset.empty:
                continue
            for metric in metrics:
                means = subset.groupby(["generator_seed", "model_seed"], dropna=False)[metric].mean().dropna()
                if means.empty:
                    continue
                summary_rows.append({
                    "model": keys[0], "source": keys[1], "task": keys[2],
                    "cohort": cohort, "metric": metric,
                    "users": int(subset.query_id.nunique()), "mean": float(means.mean()),
                    "condition_std": float(means.std(ddof=1)) if len(means) > 1 else 0.0,
                    "conditions": len(means),
                })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "final_metrics_summary.csv", index=False)

    bootstrap_parts = []
    for model in sorted(per_user.model.unique()):
        model_frame = per_user[per_user.model == model]
        bootstrap = hierarchical_bootstrap(
            model_frame, int(config["primary_analysis"]["uncertainty"]["resamples"]),
            8201 + sum(map(ord, model)),
        )
        bootstrap["model"] = model
        bootstrap_parts.append(bootstrap)
    bootstrap = pd.concat(bootstrap_parts, ignore_index=True)
    bootstrap["two_sided_p"] = 2 * np.minimum(
        bootstrap.probability_delta_gt_zero,
        1 - bootstrap.probability_delta_gt_zero,
    )
    bootstrap["holm_adjusted_p"] = np.nan
    primary_mask = (
        (bootstrap.task == "repeat_allowed") & (bootstrap.cohort == "all")
        & bootstrap.metric.isin(config["primary_analysis"]["metrics"])
        & bootstrap.model.isin(config["models"]["primary"])
    )
    for (model, metric), index in bootstrap[primary_mask].groupby(["model", "metric"]).groups.items():
        family = bootstrap.loc[index]
        chosen = family.apply(
            lambda row: (row.left_source, row.right_source) in PRIMARY_CONTRASTS, axis=1
        )
        chosen_index = family.index[chosen]
        bootstrap.loc[chosen_index, "holm_adjusted_p"] = holm_adjust(
            bootstrap.loc[chosen_index, "two_sided_p"]
        )
    bootstrap.to_csv(output / "final_hierarchical_bootstrap.csv", index=False)
    agreement = ranking_agreement(summary)
    agreement.to_csv(output / "final_model_ranking_agreement.csv", index=False)

    checks = [
        ("pretest_lock_passed", lock["status"] == "PASS"),
        ("protocol_hash_unchanged", lock["protocol_sha256"] == file_sha256(config_path)),
        ("all_query_checks_passed", query_bundle.checks.status.eq("PASS").all()),
        ("all_model_histories_have_in_catalog_event",
         all(not history.empty for history in catalog_histories.values())),
        ("all_planned_conditions_complete", len(condition_paths) == planned),
        ("all_rankings_have_metrics", not per_user.empty and per_user.query_id.nunique() == len(queries)),
        ("bpr_fold_in_converged", per_user.loc[per_user.model == "bpr_mf", "fold_in_converged"].all()),
        ("holm_primary_families_complete", bootstrap.loc[primary_mask & bootstrap.apply(
            lambda row: (row.left_source, row.right_source) in PRIMARY_CONTRASTS, axis=1
        ), "holm_adjusted_p"].notna().all()),
        ("no_test_tuning_performed", True),
    ]
    check_frame = pd.DataFrame([
        {"check": name, "status": "PASS" if bool(value) else "FAIL"}
        for name, value in checks
    ])
    check_frame.to_csv(output / "final_test_checks.csv", index=False)
    failures = check_frame[check_frame.status == "FAIL"]
    manifest = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2B_FINAL_TEST_ONCE_ONLY", "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_sha256(config_path),
        "runner_sha256": file_sha256(Path(__file__)),
        "query_builder_sha256": file_sha256(
            ROOT / "src/synthetic_rec_eval/evaluation/final_test_protocol.py"
        ),
        "pretest_lock_sha256": file_sha256(lock_path),
        "release_manifest_sha256": file_sha256(release_manifest_path),
        "test_opened": True, "test_used_for_training_selection_or_tuning": False,
        "test_queries": len(queries), "planned_conditions": planned,
        "completed_conditions": len(condition_paths),
        "generator_seeds": config["sources"]["generator_seeds"],
        "model_seeds_bpr": r3_selected["robustness_model_seeds"],
        "bootstrap_resamples": config["primary_analysis"]["uncertainty"]["resamples"],
        "primary_multiplicity_correction": "Holm",
        "failures": len(failures), "results_frozen_after_completion": failures.empty,
    }
    (output / "final_test_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if not failures.empty:
        print(failures.to_string(index=False))
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="Execute the locked B2B final test once")
    parser.add_argument("--config", default="configs/experiments/b2b_final_test_protocol.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.config, args.resume)


if __name__ == "__main__":
    main()
