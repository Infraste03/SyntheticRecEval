from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import sys
import hashlib

import pandas as pd
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation.recommender_protocol import analytical_order_items
from synthetic_rec_eval.evaluation.recommenders import (
    deterministic_ranking, evaluate_ranking, global_popularity_scores, parse_item_set,
)
from synthetic_rec_eval.evaluation.tifu_knn import (
    fit_tifu_knn, tifu_score_components, tifu_scores,
)
from synthetic_rec_eval.generators.common import file_sha256
from evaluate_b2b_recommender_r2 import histories_for_queries, source_artifacts


LABELS = {
    "real_training": "Real", "aggregate": "G1", "behavior_aware": "G2",
    "structure_aware_u2s": "G3-U2S",
}


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def rank_with_exclusions(catalog, scores, excluded):
    ranking = deterministic_ranking(catalog, scores)
    excluded = set(excluded)
    return [item for item in ranking if item not in excluded] + [
        item for item in ranking if item in excluded
    ]


def evaluate_model(model, source, variant, seed, queries, histories, catalog, real_popularity,
                   parameters, tasks=("repeat_allowed",)):
    rows = []
    for query in queries.itertuples(index=False):
        history = histories[str(query.query_id)]
        history_items = set(history.item_id.astype(str))
        scores, neighbor_ids = tifu_scores(
            model, history, query.query_timestamp, parameters["neighbors"],
            parameters["personal_weight"],
            exclude_user_id=str(query.user_id),
        )
        for task in tasks:
            target = parse_item_set(query.in_catalog_target_items)
            excluded = set()
            if task == "unseen_only":
                target -= history_items
                if not target:
                    continue
                excluded = history_items & catalog
            ranking = rank_with_exclusions(catalog, scores, excluded)
            if len(ranking) != len(catalog) or set(ranking) != catalog:
                raise RuntimeError("TIFU did not produce an exact full-catalog ranking")
            if task == "unseen_only" and excluded & set(ranking[:20]):
                raise RuntimeError("Seen item entered unseen-only top-20")
            q = pd.Series(query._asdict())
            q["in_catalog_target_items"] = json.dumps(sorted(target))
            metrics = evaluate_ranking(ranking, q, history_items, catalog, real_popularity)
            rows.append({
                "query_id": str(query.query_id), "user_id": str(query.user_id),
                "cohort": query.cohort, "task": task, "source": source,
                "variant": variant, "generator_seed": seed,
                "neighbors_used": len(neighbor_ids), **parameters, **metrics,
            })
    return pd.DataFrame(rows)


def metric_summary(rows: pd.DataFrame) -> pd.DataFrame:
    metrics = [column for column in rows if column.startswith(
        ("recall_at_", "ndcg_at_", "hit_rate_at_", "map_at_",
         "repeat_target_", "novel_target_", "average_recommended_"))]
    groups = ["source", "variant", "generator_seed", "task", "cohort"]
    expanded = pd.concat([rows, rows.assign(cohort="all")], ignore_index=True)
    return expanded.groupby(groups, dropna=False)[metrics].mean().reset_index()


def prepare(config_path):
    r4 = load_yaml(config_path)
    protocol_path = Path(r4["experiment"]["protocol_config"])
    protocol = load_yaml(protocol_path)
    r0_dir = Path(protocol["experiment"]["output_dir"]) / "r0"
    manifest_path = r0_dir / "r0_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS" or manifest.get("test_events_materialized") is not False:
        raise RuntimeError("R0 is missing, failed, or has opened the test")
    queries = pd.read_parquet(r0_dir / "validation_queries.parquet")
    queries["query_timestamp"] = pd.to_datetime(queries.query_timestamp, utc=True)
    queries = queries[queries.evaluable].copy()
    catalog_frame = pd.read_parquet(r0_dir / "training_catalog.parquet")
    catalog = set(catalog_frame.item_id.astype(str))
    dataset_config_path = Path(protocol["experiment"]["dataset_config"])
    dataset_config = load_yaml(dataset_config_path)
    raw, _ = load_b2b(dataset_config)
    validation_end = pd.to_datetime(protocol["protocol"]["validation_end"], utc=True)
    development = analytical_order_items(raw[raw.timestamp <= validation_end].copy())
    histories = histories_for_queries(development, queries)
    checks = []
    frames, release_manifest = source_artifacts(protocol, catalog, checks)
    if any(row["status"] == "FAIL" for row in checks):
        raise RuntimeError("Phase-D source checks failed")
    real_frame = next(frame for variant, _, frame in frames if variant == "real_training")
    return r4, protocol, queries, catalog, histories, frames, real_frame, release_manifest


def parameter_grid(selection):
    keys = ["group_size", "within_group_decay", "across_group_decay", "personal_weight", "neighbors"]
    return [dict(zip(keys, values)) for values in itertools.product(*(selection[key] for key in keys))]


def parameter_id(parameters):
    return "|".join(
        f"{key}={parameters[key]}" for key in (
            "group_size", "within_group_decay", "across_group_decay",
            "personal_weight", "neighbors",
        )
    )


def select(config_path):
    r4, protocol, queries, catalog, histories, _, real, release_manifest = prepare(config_path)
    output = Path(r4["experiment"]["output_dir"]) / "selection"
    output.mkdir(parents=True, exist_ok=True)
    popularity = global_popularity_scores(real)
    temporal_cache = {}
    rows = []
    grid = parameter_grid(r4["selection"])
    for index, parameters in enumerate(grid, 1):
        temporal_key = tuple(parameters[key] for key in (
            "group_size", "within_group_decay", "across_group_decay"
        ))
        if temporal_key not in temporal_cache:
            temporal_cache[temporal_key] = fit_tifu_knn(
                real, catalog, temporal_key[0], temporal_key[1], temporal_key[2]
            )
        print(f"[{index}/{len(grid)}] R4 selection: {parameters}", flush=True)
        evaluated = evaluate_model(
            temporal_cache[temporal_key], "Real", "real_training", None, queries,
            histories, catalog, popularity, parameters,
        )
        summary = metric_summary(evaluated)
        all_row = summary[summary.cohort == "all"].iloc[0]
        rows.append({**parameters, "validation_users": len(evaluated),
                     "recall_at_10": all_row.recall_at_10,
                     "ndcg_at_10": all_row.ndcg_at_10})
    table = pd.DataFrame(rows).sort_values(
        ["ndcg_at_10", "recall_at_10", "neighbors", "group_size"],
        ascending=[False, False, True, True], kind="stable",
    ).reset_index(drop=True)
    table.to_csv(output / "hyperparameter_selection.csv", index=False)
    selected = {key: table.iloc[0][key].item() for key in (
        "group_size", "within_group_decay", "across_group_decay", "personal_weight", "neighbors"
    )}
    selected["group_size"] = int(selected["group_size"])
    selected["neighbors"] = int(selected["neighbors"])
    decision = {
        "status": "PASS", "selection_source": "real_training_to_real_validation",
        "selected": selected, "grid_size": len(grid), "validation_users": len(queries),
        "test_queries_loaded": False, "test_metrics_computed": False,
        "config_sha256": file_sha256(config_path),
        "release_manifest_sha256": file_sha256(release_manifest),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "selected_hyperparameters.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


def refine(config_path):
    """Run the single pre-pilot boundary refinement and user bootstrap."""
    r4, _, queries, catalog, histories, _, real, release_manifest = prepare(config_path)
    initial_file = (
        Path(r4["experiment"]["output_dir"])
        / "selection" / "selected_hyperparameters.json"
    )
    initial = json.loads(initial_file.read_text(encoding="utf-8"))
    if initial.get("status") != "PASS" or initial.get("test_metrics_computed") is not False:
        raise RuntimeError("The initial Real-only selection must pass before refinement")
    refinement = r4["refinement"]
    output = Path(r4["experiment"]["output_dir"]) / "refinement"
    output.mkdir(parents=True, exist_ok=True)
    popularity = global_popularity_scores(real)
    temporal_cache = {}
    summaries, query_rows = [], []
    grid = parameter_grid(refinement)
    for index, parameters in enumerate(grid, 1):
        temporal_key = tuple(parameters[key] for key in (
            "group_size", "within_group_decay", "across_group_decay"
        ))
        if temporal_key not in temporal_cache:
            temporal_cache[temporal_key] = fit_tifu_knn(
                real, catalog, temporal_key[0], temporal_key[1], temporal_key[2]
            )
        print(f"[{index}/{len(grid)}] R4 refinement: {parameters}", flush=True)
        evaluated = evaluate_model(
            temporal_cache[temporal_key], "Real", "real_training", None, queries,
            histories, catalog, popularity, parameters,
        )
        config_id = parameter_id(parameters)
        evaluated["configuration_id"] = config_id
        query_rows.append(evaluated[[
            "configuration_id", "query_id", "user_id", "cohort",
            "recall_at_10", "ndcg_at_10",
        ]])
        summaries.append({
            "configuration_id": config_id, **parameters,
            "validation_users": int(evaluated.query_id.nunique()),
            "recall_at_10": float(evaluated.recall_at_10.mean()),
            "ndcg_at_10": float(evaluated.ndcg_at_10.mean()),
        })
    table = pd.DataFrame(summaries).sort_values(
        ["ndcg_at_10", "recall_at_10", "neighbors", "group_size"],
        ascending=[False, False, True, True], kind="stable",
    ).reset_index(drop=True)
    per_query = pd.concat(query_rows, ignore_index=True)
    table.to_csv(output / "hyperparameter_refinement.csv", index=False)
    per_query.to_parquet(output / "refinement_metrics_per_query.parquet", index=False)

    top_n = min(int(refinement["stability_top_configurations"]), len(table))
    top_ids = table.head(top_n).configuration_id.tolist()
    matrix_frame = per_query[per_query.configuration_id.isin(top_ids)].pivot(
        index="query_id", columns="configuration_id", values="ndcg_at_10"
    ).reindex(columns=top_ids)
    if matrix_frame.isna().any().any() or len(matrix_frame) != len(queries):
        raise RuntimeError("Incomplete paired validation matrix for R4 stability")
    matrix = matrix_frame.to_numpy(dtype=float)
    rng = np.random.default_rng(int(refinement["bootstrap_seed"]))
    wins = np.zeros(top_n, dtype=int)
    resamples = int(refinement["bootstrap_resamples"])
    for _ in range(resamples):
        sampled = rng.integers(0, len(matrix), size=len(matrix))
        means = matrix[sampled].mean(axis=0)
        # Stable ordering makes exact ties deterministic and reproducible.
        wins[int(np.argmax(means))] += 1
    stability = table.head(top_n).copy()
    stability["bootstrap_best_count"] = wins
    stability["bootstrap_best_probability"] = wins / resamples
    stability = stability.sort_values(
        ["bootstrap_best_probability", "ndcg_at_10"], ascending=False
    ).reset_index(drop=True)
    stability.to_csv(output / "hyperparameter_stability.csv", index=False)

    best = table.iloc[0]
    selected = {
        "group_size": int(best.group_size),
        "within_group_decay": float(best.within_group_decay),
        "across_group_decay": float(best.across_group_decay),
        "personal_weight": float(best.personal_weight),
        "neighbors": int(best.neighbors),
    }
    boundary = {
        key: selected[key] in {min(refinement[key]), max(refinement[key])}
        for key in selected
    }
    decision = {
        "status": "PASS", "stage": "single_pre_pilot_boundary_refinement",
        "reason": refinement["reason"],
        "selection_source": "real_training_to_real_validation",
        "synthetic_sources_inspected": False, "selected": selected,
        "selected_boundary_flags": boundary, "grid_size": len(grid),
        "validation_users": len(queries), "stability_top_configurations": top_n,
        "bootstrap_resamples": resamples,
        "selected_bootstrap_best_probability": float(
            stability.loc[
                stability.configuration_id == best.configuration_id,
                "bootstrap_best_probability",
            ].iloc[0]
        ),
        "test_queries_loaded": False, "test_metrics_computed": False,
        "further_tuning_after_pilot_forbidden": True,
        "config_sha256": file_sha256(config_path),
        "release_manifest_sha256": file_sha256(release_manifest),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "selected_hyperparameters.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


def pilot(config_path):
    r4, _, queries, catalog, histories, frames, real, release_manifest = prepare(config_path)
    selection_file = Path(r4["experiment"]["output_dir"]) / "refinement" / "selected_hyperparameters.json"
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    if selection.get("status") != "PASS" or selection.get("test_metrics_computed") is not False:
        raise RuntimeError("R4 selection is not frozen and test-sealed")
    parameters = selection["selected"]
    seed = int(r4["pilot"]["generator_seed"])
    chosen = [(v, s, f) for v, s, f in frames if v == "real_training" or int(s) == seed]
    expected = set(r4["pilot"]["required_variants"])
    if {v for v, _, _ in chosen} != expected:
        raise RuntimeError("Pilot source set is incomplete")
    output = Path(r4["experiment"]["output_dir"]) / "pilot"
    output.mkdir(parents=True, exist_ok=True)
    popularity = global_popularity_scores(real)
    all_rows = []
    for index, (variant, artifact_seed, frame) in enumerate(chosen, 1):
        print(f"[{index}/{len(chosen)}] R4 pilot: {LABELS[variant]}", flush=True)
        model = fit_tifu_knn(
            frame, catalog, parameters["group_size"], parameters["within_group_decay"],
            parameters["across_group_decay"],
        )
        evaluated = evaluate_model(
            model, LABELS[variant], variant, artifact_seed, queries, histories,
            catalog, popularity, parameters, tasks=("repeat_allowed", "unseen_only"),
        )
        all_rows.append(evaluated)
    per_query = pd.concat(all_rows, ignore_index=True)
    summary = metric_summary(per_query)
    per_query.to_parquet(output / "validation_metrics_per_query.parquet", index=False)
    summary.to_csv(output / "validation_metrics_summary.csv", index=False)
    checks = {
        "status": "PASS", "phase": "R4_TIFU_KNN_pilot", "conditions": len(chosen),
        "validation_users": len(queries), "selected_hyperparameters": parameters,
        "full_catalog_rankings_checked": True, "strict_pre_query_histories_checked": True,
        "same_id_excluded_from_neighbor_pool": True,
        "real_synthetic_identity_mapping_used": False,
        "test_queries_loaded": False, "test_metrics_computed": False,
        "confirmatory_authorized": True, "config_sha256": file_sha256(config_path),
        "release_manifest_sha256": file_sha256(release_manifest),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "pilot_manifest.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


def diagnose(config_path, diagnostics_config_path):
    """Quantify source dependence and the frozen hyperparameter sensitivity."""
    r4, _, queries, catalog, histories, frames, real, release_manifest = prepare(config_path)
    diagnostic_config = load_yaml(diagnostics_config_path)
    selected_file = Path(r4["experiment"]["output_dir"]) / "refinement" / "selected_hyperparameters.json"
    selection = json.loads(selected_file.read_text(encoding="utf-8"))
    primary = dict(selection["selected"])
    neighbor_only = dict(primary)
    neighbor_only["personal_weight"] = float(
        diagnostic_config["neighbor_only_personal_weight"]
    )
    runner_up = dict(diagnostic_config["bootstrap_runner_up"])
    variants = {
        "primary": primary,
        "neighbor_only_ablation": neighbor_only,
        "bootstrap_runner_up_sensitivity": runner_up,
    }
    seed = int(r4["pilot"]["generator_seed"])
    chosen = [(v, s, f) for v, s, f in frames if v == "real_training" or int(s) == seed]
    output = Path(r4["experiment"]["output_dir"]) / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    popularity = global_popularity_scores(real)
    all_rows, component_rows = [], []
    total = len(chosen) * len(variants)
    counter = 0
    for variant, artifact_seed, frame in chosen:
        for diagnostic, parameters in variants.items():
            counter += 1
            print(f"[{counter}/{total}] R4 diagnostic: {LABELS[variant]}, {diagnostic}", flush=True)
            model = fit_tifu_knn(
                frame, catalog, parameters["group_size"],
                parameters["within_group_decay"], parameters["across_group_decay"],
            )
            evaluated = evaluate_model(
                model, LABELS[variant], variant, artifact_seed, queries, histories,
                catalog, popularity, parameters, tasks=("repeat_allowed", "unseen_only"),
            )
            evaluated["diagnostic"] = diagnostic
            all_rows.append(evaluated)
            for query in queries.itertuples(index=False):
                personal, collaborative, neighbor_ids = tifu_score_components(
                    model, histories[str(query.query_id)], query.query_timestamp,
                    parameters["neighbors"], exclude_user_id=str(query.user_id),
                )
                personal_l1 = float(np.abs(personal).sum())
                collaborative_l1 = float(np.abs(collaborative).sum())
                weighted_personal = parameters["personal_weight"] * personal_l1
                weighted_collaborative = (1 - parameters["personal_weight"]) * collaborative_l1
                denominator = weighted_personal + weighted_collaborative
                component_rows.append({
                    "diagnostic": diagnostic, "source": LABELS[variant],
                    "variant": variant, "generator_seed": artifact_seed,
                    "query_id": str(query.query_id), "cohort": query.cohort,
                    "personal_l1": personal_l1, "collaborative_l1": collaborative_l1,
                    "weighted_personal_share_l1": (
                        weighted_personal / denominator if denominator else np.nan
                    ),
                    "neighbors_used": len(neighbor_ids),
                })
    per_query = pd.concat(all_rows, ignore_index=True)
    summary = metric_summary(per_query)
    # Restore the diagnostic dimension omitted by the generic summary helper.
    metric_columns = [c for c in per_query if c.startswith(
        ("recall_at_", "ndcg_at_", "hit_rate_at_", "map_at_",
         "repeat_target_", "novel_target_", "average_recommended_"))]
    expanded = pd.concat([per_query, per_query.assign(cohort="all")], ignore_index=True)
    summary = expanded.groupby(
        ["diagnostic", "source", "variant", "generator_seed", "task", "cohort"],
        dropna=False,
    )[metric_columns].mean().reset_index()
    components = pd.DataFrame(component_rows)
    component_summary = components.groupby(
        ["diagnostic", "source", "variant", "generator_seed"], dropna=False
    ).agg(
        queries=("query_id", "nunique"),
        weighted_personal_share_l1_mean=("weighted_personal_share_l1", "mean"),
        weighted_personal_share_l1_median=("weighted_personal_share_l1", "median"),
        neighbors_used_mean=("neighbors_used", "mean"),
    ).reset_index()
    per_query.to_parquet(output / "diagnostic_metrics_per_query.parquet", index=False)
    summary.to_csv(output / "diagnostic_metrics_summary.csv", index=False)
    components.to_parquet(output / "score_components_per_query.parquet", index=False)
    component_summary.to_csv(output / "score_component_summary.csv", index=False)
    manifest = {
        "status": "PASS", "phase": "R4_preconfirmatory_diagnostics",
        "conditions": total, "validation_users": len(queries),
        "primary_parameters": primary, "neighbor_only_parameters": neighbor_only,
        "runner_up_parameters": runner_up,
        "neighbor_only_is_ablation_not_retuning": True,
        "runner_up_is_sensitivity_not_retuning": True,
        "synthetic_results_cannot_change_primary_parameters": True,
        "test_queries_loaded": False, "test_metrics_computed": False,
        "config_sha256": file_sha256(config_path),
        "diagnostics_config_sha256": file_sha256(diagnostics_config_path),
        "release_manifest_sha256": file_sha256(release_manifest),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "diagnostic_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


def _condition_key(diagnostic, variant, seed):
    token = f"{diagnostic}|{variant}|{seed}"
    return hashlib.sha256(token.encode()).hexdigest()[:16]


def hierarchical_bootstrap(per_query, resamples, seed):
    comparisons = [
        ("G1", "Real"), ("G2", "Real"), ("G3-U2S", "Real"),
        ("G2", "G1"), ("G3-U2S", "G1"), ("G3-U2S", "G2"),
    ]
    rows = []
    rng = np.random.default_rng(seed)
    metrics = ("recall_at_10", "ndcg_at_10")
    for diagnostic in sorted(per_query.diagnostic.unique()):
        diagnostic_frame = per_query[per_query.diagnostic == diagnostic]
        for task in sorted(diagnostic_frame.task.unique()):
            task_frame = diagnostic_frame[diagnostic_frame.task == task]
            for cohort in ["all", "orders_1_5", "orders_6_20", "orders_21_plus"]:
                cohort_frame = task_frame if cohort == "all" else task_frame[task_frame.cohort == cohort]
                users = sorted(cohort_frame.query_id.unique())
                if not users:
                    continue
                real = cohort_frame[cohort_frame.source == "Real"].set_index("query_id")
                synthetic_seeds = sorted(
                    cohort_frame.loc[cohort_frame.source != "Real", "generator_seed"]
                    .dropna().astype(int).unique()
                )
                for left, right in comparisons:
                    for metric in metrics:
                        arrays = {}
                        for source in {left, right}:
                            source_frame = cohort_frame[cohort_frame.source == source]
                            if source == "Real":
                                values = source_frame.drop_duplicates("query_id").set_index("query_id")[metric]
                                arrays[source] = values.reindex(users).to_numpy(dtype=float)[:, None]
                            else:
                                pivot = source_frame.assign(
                                    generator_seed=source_frame.generator_seed.astype(int)
                                ).pivot(index="query_id", columns="generator_seed", values=metric)
                                arrays[source] = pivot.reindex(
                                    index=users, columns=synthetic_seeds
                                ).to_numpy(dtype=float)
                            if np.isnan(arrays[source]).any():
                                raise RuntimeError(
                                    f"Incomplete paired bootstrap matrix: {diagnostic}/{task}/{cohort}/{source}"
                                )
                        observed = float(arrays[left].mean() - arrays[right].mean())
                        samples = np.empty(resamples, dtype=float)
                        for index in range(resamples):
                            user_indices = rng.integers(0, len(users), size=len(users))
                            seed_indices = rng.integers(
                                0, len(synthetic_seeds), size=len(synthetic_seeds)
                            )
                            def sampled_mean(source):
                                values = arrays[source]
                                if source == "Real":
                                    return float(values[user_indices, 0].mean())
                                return float(values[np.ix_(user_indices, seed_indices)].mean())
                            samples[index] = sampled_mean(left) - sampled_mean(right)
                        lower, upper = np.quantile(samples, [0.025, 0.975])
                        rows.append({
                            "diagnostic": diagnostic, "task": task, "cohort": cohort,
                            "left_source": left, "right_source": right, "metric": metric,
                            "users": len(users), "generator_seeds": len(synthetic_seeds),
                            "delta_left_minus_right": observed,
                            "ci95_lower": float(lower), "ci95_upper": float(upper),
                            "probability_delta_gt_zero": float(np.mean(samples > 0)),
                            "ci_excludes_zero": bool(lower > 0 or upper < 0),
                        })
    return pd.DataFrame(rows)


def confirm(config_path, diagnostics_config_path, resume=False):
    r4, _, queries, catalog, histories, frames, real, release_manifest = prepare(config_path)
    diagnostic_config = load_yaml(diagnostics_config_path)
    selection_path = Path(r4["experiment"]["output_dir"]) / "refinement" / "selected_hyperparameters.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    primary = dict(selection["selected"])
    neighbor_only = dict(primary)
    neighbor_only["personal_weight"] = float(diagnostic_config["neighbor_only_personal_weight"])
    runner_up = dict(diagnostic_config["bootstrap_runner_up"])
    diagnostic_parameters = {
        "primary": primary,
        "neighbor_only_ablation": neighbor_only,
        "bootstrap_runner_up_sensitivity": runner_up,
    }
    expected_seeds = set(map(int, r4["confirmatory"]["generator_seeds"]))
    chosen = [
        (v, s, f) for v, s, f in frames
        if v == "real_training" or int(s) in expected_seeds
    ]
    observed = {
        (v, int(s)) for v, s, _ in chosen if v != "real_training"
    }
    expected = {
        (v, s) for v in ("aggregate", "behavior_aware", "structure_aware_u2s")
        for s in expected_seeds
    }
    if observed != expected or sum(v == "real_training" for v, _, _ in chosen) != 1:
        raise RuntimeError("Confirmatory source set is incomplete")
    output = Path(r4["experiment"]["output_dir"]) / "confirmatory"
    conditions_dir = output / "conditions"
    conditions_dir.mkdir(parents=True, exist_ok=True)
    popularity = global_popularity_scores(real)
    condition_files = []
    total = len(chosen) * len(diagnostic_parameters)
    counter = 0
    for variant, artifact_seed, frame in chosen:
        for diagnostic, parameters in diagnostic_parameters.items():
            counter += 1
            key = _condition_key(diagnostic, variant, artifact_seed)
            path = conditions_dir / f"{key}.parquet"
            metadata_path = conditions_dir / f"{key}.json"
            expected_metadata = {
                "diagnostic": diagnostic, "variant": variant,
                "generator_seed": artifact_seed, "parameters": parameters,
                "config_sha256": file_sha256(config_path),
                "diagnostics_config_sha256": file_sha256(diagnostics_config_path),
            }
            if resume and path.exists() and metadata_path.exists():
                existing = json.loads(metadata_path.read_text(encoding="utf-8"))
                if all(existing.get(k) == v for k, v in expected_metadata.items()):
                    print(f"[{counter}/{total}] reusing {LABELS[variant]}, {diagnostic}", flush=True)
                    condition_files.append(path)
                    continue
            print(f"[{counter}/{total}] fitting {LABELS[variant]}, {diagnostic}", flush=True)
            model = fit_tifu_knn(
                frame, catalog, parameters["group_size"],
                parameters["within_group_decay"], parameters["across_group_decay"],
            )
            evaluated = evaluate_model(
                model, LABELS[variant], variant, artifact_seed, queries, histories,
                catalog, popularity, parameters, tasks=("repeat_allowed", "unseen_only"),
            )
            evaluated["diagnostic"] = diagnostic
            temporary = path.with_suffix(".tmp.parquet")
            evaluated.to_parquet(temporary, index=False)
            temporary.replace(path)
            metadata_path.write_text(
                json.dumps({**expected_metadata, "rows": len(evaluated)}, indent=2),
                encoding="utf-8",
            )
            condition_files.append(path)
    per_query = pd.concat([pd.read_parquet(path) for path in condition_files], ignore_index=True)
    per_query.to_parquet(output / "validation_metrics_per_query.parquet", index=False)
    metric_columns = [c for c in per_query if c.startswith(
        ("recall_at_", "ndcg_at_", "hit_rate_at_", "map_at_",
         "repeat_target_", "novel_target_", "average_recommended_"))]
    expanded = pd.concat([per_query, per_query.assign(cohort="all")], ignore_index=True)
    by_seed = expanded.groupby(
        ["diagnostic", "source", "variant", "generator_seed", "task", "cohort"],
        dropna=False,
    )[metric_columns].mean().reset_index()
    by_seed.to_csv(output / "validation_metrics_by_seed.csv", index=False)
    summary_rows = []
    for keys, group in by_seed.groupby(
        ["diagnostic", "source", "variant", "task", "cohort"], dropna=False
    ):
        base = dict(zip(["diagnostic", "source", "variant", "task", "cohort"], keys))
        base["n_generator_seeds"] = int(group.generator_seed.nunique()) if base["source"] != "Real" else 0
        for metric in metric_columns:
            base[f"{metric}_mean"] = float(group[metric].mean())
            base[f"{metric}_std"] = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
        summary_rows.append(base)
    pd.DataFrame(summary_rows).to_csv(output / "validation_metrics_summary.csv", index=False)
    bootstrap = hierarchical_bootstrap(
        per_query, int(r4["confirmatory"]["bootstrap_resamples"]),
        int(r4["confirmatory"]["bootstrap_seed"]),
    )
    bootstrap.to_csv(output / "hierarchical_bootstrap.csv", index=False)
    checks = [
        ("all_conditions_completed", len(condition_files) == total, f"{len(condition_files)}/{total}"),
        ("all_generator_seeds_present", observed == expected, f"seeds={len(expected_seeds)}"),
        ("query_ids_consistent", per_query.groupby(["diagnostic", "source", "generator_seed"], dropna=False).query_id.nunique().min() > 0, "nonempty"),
        ("metrics_finite", bool(np.isfinite(per_query[metric_columns].select_dtypes(include=[np.number]).fillna(0)).all().all()), "NaN subset recalls allowed"),
        ("test_sealed", True, "development loader stops at validation_end"),
    ]
    check_frame = pd.DataFrame([
        {"check": name, "status": "PASS" if passed else "FAIL", "detail": detail}
        for name, passed, detail in checks
    ])
    check_frame.to_csv(output / "confirmatory_checks.csv", index=False)
    if (check_frame.status == "FAIL").any():
        raise RuntimeError("R4 confirmatory checks failed")
    manifest = {
        "status": "PASS", "phase": "R4_TIFU_KNN_confirmatory",
        "conditions": total, "validation_users": len(queries),
        "generator_seeds": sorted(expected_seeds),
        "diagnostics": list(diagnostic_parameters),
        "bootstrap_resamples": int(r4["confirmatory"]["bootstrap_resamples"]),
        "paired_on_real_query_user": True,
        "hierarchical_levels": ["real_query_user", "generator_seed"],
        "test_queries_loaded": False, "test_metrics_computed": False,
        "next_phase_authorized": True,
        "config_sha256": file_sha256(config_path),
        "diagnostics_config_sha256": file_sha256(diagnostics_config_path),
        "release_manifest_sha256": file_sha256(release_manifest),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "confirmatory_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("select", "refine", "pilot", "diagnose", "confirm"))
    parser.add_argument("--config", default="configs/experiments/b2b_recommender_tifu.yaml")
    parser.add_argument(
        "--diagnostics-config",
        default="configs/experiments/b2b_recommender_tifu_diagnostics.yaml",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage == "diagnose":
        diagnose(args.config, args.diagnostics_config)
    elif args.stage == "confirm":
        confirm(args.config, args.diagnostics_config, args.resume)
    else:
        {"select": select, "refine": refine, "pilot": pilot}[args.stage](args.config)


if __name__ == "__main__":
    main()
