from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path, PureWindowsPath
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation.item_knn import (
    basket_pair_statistics, build_basket_item_knn, item_knn_ranking,
    query_context_weights,
)
from synthetic_rec_eval.evaluation.recommender_protocol import analytical_order_items
from synthetic_rec_eval.evaluation.recommenders import (
    evaluate_ranking, global_popularity_scores, parse_item_set,
)
from synthetic_rec_eval.generators.common import file_sha256


VARIANT_LABELS = {
    "real_training": "Real", "aggregate": "G1",
    "behavior_aware": "G2", "structure_aware_u2s": "G3-U2S",
}
COHORTS = ["all", "orders_1_5", "orders_6_20", "orders_21_plus"]


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def add_check(rows: list[dict], name: str, passed: bool, detail: str) -> None:
    rows.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})


def histories_for_queries(
    development: pd.DataFrame, queries: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    histories = {}
    users = development.user_id.astype(str)
    for query in queries.itertuples(index=False):
        history = development[
            (users == str(query.user_id)) & (development.timestamp < query.query_timestamp)
        ].copy()
        if history.empty or not (history.timestamp < query.query_timestamp).all():
            raise RuntimeError(f"Invalid history for {query.query_id}")
        histories[str(query.query_id)] = history
    return histories


def source_artifacts(config: dict, catalog: set[str], checks: list[dict]):
    release_dir = Path(config["experiment"]["release_dir"])
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    add_check(checks, "phase_d_release_passed", manifest.get("status") == "PASS", str(manifest_path))
    add_check(checks, "phase_d_test_not_used",
              manifest.get("test_window_used_for_generation_or_selection") is False,
              "release manifest")
    seeds = list(map(int, config["sources"]["synthetic_seeds"]))
    artifacts = []
    for artifact in manifest["artifacts"]:
        variant = artifact["variant"]
        if variant not in VARIANT_LABELS:
            continue
        if variant == "real_training" or int(artifact["seed"]) in seeds:
            artifacts.append(artifact)
    expected = {
        (variant, seed) for variant in (
            "aggregate", "behavior_aware", "structure_aware_u2s"
        ) for seed in seeds
    }
    observed = {
        (a["variant"], int(a["seed"])) for a in artifacts
        if a["variant"] != "real_training"
    }
    add_check(checks, "all_registered_synthetic_artifacts_present", observed == expected,
              f"observed={len(observed)}, expected={len(expected)}")
    frames = []
    train_end = pd.to_datetime(config["protocol"]["train_end"], utc=True)
    for artifact in artifacts:
        registered_path = str(artifact["path"])
        path = Path(registered_path)
        if not path.exists():
            if "\\" in registered_path:
                windows_path = PureWindowsPath(registered_path)
                parts = windows_path.parts
                release_name = manifest_path.parent.name
                positions = [i for i, part in enumerate(parts) if part == release_name]
                relative_parts = (
                    parts[positions[-1] + 1:] if positions else (windows_path.name,)
                )
                portable_path = manifest_path.parent.joinpath(*relative_parts)
            else:
                portable_path = manifest_path.parent / path.name
            if portable_path.exists():
                path = portable_path
        if not path.exists() or file_sha256(path) != artifact["file_sha256"]:
            raise RuntimeError(f"Missing or modified Phase-D artifact: {path}")
        frame = pd.read_parquet(path)
        frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
        variant, seed = artifact["variant"], artifact.get("seed")
        if set(frame.item_id.astype(str)) != catalog:
            raise RuntimeError(f"Catalog mismatch: {variant}, seed={seed}")
        if frame.timestamp.max() > train_end:
            raise RuntimeError(f"Training-cutoff violation: {variant}, seed={seed}")
        if frame.duplicated(["order_id", "item_id"]).any():
            raise RuntimeError(f"Duplicate analytical order-item pair: {variant}, seed={seed}")
        frames.append((variant, seed, frame))
    add_check(checks, "artifact_hash_catalog_cutoff_and_uniqueness_valid", True,
              f"artifacts={len(frames)}")
    return frames, manifest_path


def evaluate_condition(
    model, source: str, variant: str, seed: int | None,
    queries: pd.DataFrame, histories: dict[str, pd.DataFrame], catalog: set[str],
    fallback: pd.Series, real_popularity: pd.Series, query_baskets: int,
    task: str, neighbor_k: int, shrinkage: float,
) -> tuple[pd.DataFrame, list[dict]]:
    rows, examples = [], []
    for query in queries.itertuples(index=False):
        query_id = str(query.query_id)
        history = histories[query_id]
        history_items = set(history.item_id.astype(str))
        context = query_context_weights(
            history, query.query_timestamp, query_baskets=query_baskets
        )
        target = parse_item_set(query.in_catalog_target_items)
        excluded: set[str] = set()
        if task == "unseen_only":
            target -= history_items
            if not target:
                continue
            excluded = history_items & catalog
        elif task != "repeat_allowed":
            raise ValueError(f"Unknown task: {task}")
        ranking, candidate_count = item_knn_ranking(
            model, context, catalog, fallback, excluded_items=excluded
        )
        if len(ranking) != len(catalog) or set(ranking) != catalog:
            raise RuntimeError("Item-kNN did not return an exact full-catalog ranking")
        if len(ranking) != len(set(ranking)):
            raise RuntimeError("Item-kNN returned duplicate recommendations")
        if task == "unseen_only" and excluded & set(ranking[:20]):
            raise RuntimeError("Seen item entered unseen-only top-20")
        query_series = pd.Series(query._asdict())
        query_series["in_catalog_target_items"] = json.dumps(sorted(target))
        metrics = evaluate_ranking(
            ranking, query_series, history_items, catalog, real_popularity
        )
        row = {
            "query_id": query_id, "user_id": str(query.user_id),
            "cohort": query.cohort, "model": "basket_item_knn", "task": task,
            "source": source, "variant": variant, "generator_seed": seed,
            "neighbor_k": neighbor_k, "shrinkage": shrinkage,
            "context_baskets": query_baskets, "context_item_count": len(context),
            "candidate_count": candidate_count,
            "model_candidate_available": candidate_count > 0,
            "target_count": len(target),
            "top20_items": json.dumps(ranking[:20], separators=(",", ":")),
            **metrics,
        }
        rows.append(row)
        if len(examples) < 5:
            examples.append({
                "source": source, "variant": variant, "generator_seed": seed,
                "task": task, "query_id": query_id, "cohort": query.cohort,
                "context_items": json.dumps(sorted(context)),
                "target_items": json.dumps(sorted(target)),
                "candidate_count": candidate_count,
                "top20_items": row["top20_items"],
            })
    return pd.DataFrame(rows), examples


def aggregate(per_user: pd.DataFrame, catalog_size: int) -> pd.DataFrame:
    metric_columns = [column for column in per_user if column.startswith((
        "recall_", "ndcg_", "hit_rate_", "map_", "repeat_target_recall_",
        "novel_target_recall_", "average_recommended_",
    ))]
    keys = ["model", "task", "source", "variant", "generator_seed",
            "neighbor_k", "shrinkage", "context_baskets"]
    rows = []
    for values, group in per_user.groupby(keys, dropna=False):
        for cohort in COHORTS:
            subset = group if cohort == "all" else group[group.cohort == cohort]
            if subset.empty:
                continue
            row = dict(zip(keys, values))
            row.update({
                "cohort": cohort, "users": len(subset),
                "user_coverage": float(subset.model_candidate_available.mean()),
                "mean_candidate_count": float(subset.candidate_count.mean()),
            })
            for metric in metric_columns:
                row[metric] = float(subset[metric].mean())
            recommended = set()
            for value in subset.top20_items:
                recommended.update(json.loads(value))
            row["recommendation_catalog_coverage_at_20"] = len(recommended) / catalog_size
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_across_seeds(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["model", "task", "source", "variant", "cohort",
            "neighbor_k", "shrinkage", "context_baskets"]
    metrics = [column for column in summary if column not in {
        *keys, "generator_seed", "users"
    } and pd.api.types.is_numeric_dtype(summary[column])]
    long_rows = []
    for values, group in summary.groupby(keys, dropna=False):
        base = dict(zip(keys, values))
        for metric in metrics:
            observed = group[metric].dropna().astype(float)
            if observed.empty:
                continue
            std = float(observed.std(ddof=1)) if len(observed) > 1 else 0.0
            long_rows.append({
                **base, "metric": metric, "n_seeds": len(observed),
                "mean": float(observed.mean()), "std": std,
                "ci95_half_width": 1.96 * std / np.sqrt(len(observed)),
                "min": float(observed.min()), "max": float(observed.max()),
            })
    across = pd.DataFrame(long_rows)
    real = across[across.variant == "real_training"][
        ["model", "task", "cohort", "metric", "mean"]
    ].rename(columns={"mean": "real_value"})
    gaps = across[across.variant != "real_training"].merge(
        real, on=["model", "task", "cohort", "metric"], how="left", validate="many_to_one"
    )
    gaps["signed_gap_from_real"] = gaps["mean"] - gaps["real_value"]
    gaps["absolute_gap_from_real"] = gaps.signed_gap_from_real.abs()
    return across, gaps


def hyperparameter_selection_stability(
    selection_users: pd.DataFrame, bootstrap_seed: int, resamples: int
) -> pd.DataFrame:
    """User bootstrap frequency with which each Real-validation setting wins."""
    if resamples <= 0:
        raise ValueError("bootstrap_resamples must be positive")
    configurations = (
        selection_users[["neighbor_k", "shrinkage"]].drop_duplicates()
        .sort_values(["neighbor_k", "shrinkage"], kind="stable")
        .reset_index(drop=True)
    )
    users = sorted(selection_users.query_id.astype(str).unique())
    expected = len(users) * len(configurations)
    if len(selection_users) != expected:
        raise ValueError("Hyperparameter stability requires a complete user/config grid")
    ndcg = selection_users.pivot(
        index="query_id", columns=["neighbor_k", "shrinkage"], values="ndcg_at_10"
    ).reindex(users)
    recall = selection_users.pivot(
        index="query_id", columns=["neighbor_k", "shrinkage"], values="recall_at_10"
    ).reindex(users)
    columns = list(ndcg.columns)
    rng = np.random.default_rng(bootstrap_seed)
    wins = {tuple(column): 0 for column in columns}
    for _ in range(resamples):
        sample = rng.integers(0, len(users), size=len(users))
        mean_ndcg = ndcg.to_numpy()[sample].mean(axis=0)
        mean_recall = recall.to_numpy()[sample].mean(axis=0)
        order = sorted(
            range(len(columns)),
            key=lambda index: (
                -mean_ndcg[index], -mean_recall[index],
                -float(columns[index][1]), int(columns[index][0]),
            ),
        )
        wins[tuple(columns[order[0]])] += 1
    rows = []
    for k, shrinkage in columns:
        rows.append({
            "neighbor_k": int(k), "shrinkage": float(shrinkage),
            "bootstrap_resamples": resamples,
            "selection_count": wins[(k, shrinkage)],
            "selection_probability": wins[(k, shrinkage)] / resamples,
        })
    return pd.DataFrame(rows).sort_values(
        ["selection_probability", "neighbor_k", "shrinkage"],
        ascending=[False, True, True], kind="stable",
    )


def paired_two_level_bootstrap(
    per_user: pd.DataFrame, bootstrap_seed: int, resamples: int,
) -> pd.DataFrame:
    """Bootstrap paired users and generator seeds for utility differences.

    Generator seeds quantify release variability; paired user resampling
    quantifies finite-validation-cohort uncertainty. The real condition is
    paired on query_id and is never treated as multiple independent datasets.
    """
    rng = np.random.default_rng(bootstrap_seed)
    metrics = ["recall_at_10", "ndcg_at_10", "hit_rate_at_10"]
    comparisons = [
        ("G1", "Real"), ("G2", "Real"), ("G3-U2S", "Real"),
        ("G3-U2S", "G1"), ("G3-U2S", "G2"),
    ]
    rows = []
    for task in ["repeat_allowed", "unseen_only"]:
        task_frame = per_user[per_user.task == task]
        for cohort in COHORTS:
            cohort_frame = task_frame if cohort == "all" else task_frame[
                task_frame.cohort == cohort
            ]
            for left_source, right_source in comparisons:
                left = cohort_frame[cohort_frame.source == left_source]
                right = cohort_frame[cohort_frame.source == right_source]
                common_users = sorted(set(left.query_id.astype(str)) & set(right.query_id.astype(str)))
                if not common_users:
                    continue
                for metric in metrics:
                    left_matrix = left.pivot(
                        index="query_id", columns="generator_seed", values=metric
                    ).reindex(common_users)
                    if right_source == "Real":
                        right_vector = (
                            right.drop_duplicates("query_id").set_index("query_id")[metric]
                            .reindex(common_users).to_numpy(dtype=float)
                        )
                        right_matrix = None
                    else:
                        right_matrix = right.pivot(
                            index="query_id", columns="generator_seed", values=metric
                        ).reindex(common_users)
                        common_seeds = sorted(set(left_matrix.columns) & set(right_matrix.columns))
                        left_matrix = left_matrix[common_seeds]
                        right_matrix = right_matrix[common_seeds]
                    left_values = left_matrix.to_numpy(dtype=float)
                    if np.isnan(left_values).any() or (
                        right_matrix is not None and np.isnan(right_matrix.to_numpy(dtype=float)).any()
                    ) or (right_matrix is None and np.isnan(right_vector).any()):
                        raise ValueError("Bootstrap comparison contains missing paired values")
                    observed_left = float(left_values.mean())
                    observed_right = (
                        float(right_vector.mean()) if right_matrix is None
                        else float(right_matrix.to_numpy(dtype=float).mean())
                    )
                    deltas = np.empty(resamples, dtype=float)
                    for draw in range(resamples):
                        user_index = rng.integers(0, len(common_users), size=len(common_users))
                        seed_index = rng.integers(
                            0, left_values.shape[1], size=left_values.shape[1]
                        )
                        left_mean = float(left_values[user_index][:, seed_index].mean())
                        if right_matrix is None:
                            right_mean = float(right_vector[user_index].mean())
                        else:
                            right_values = right_matrix.to_numpy(dtype=float)
                            right_mean = float(right_values[user_index][:, seed_index].mean())
                        deltas[draw] = left_mean - right_mean
                    lower, upper = np.quantile(deltas, [0.025, 0.975])
                    rows.append({
                        "task": task, "cohort": cohort, "metric": metric,
                        "left_source": left_source, "right_source": right_source,
                        "users": len(common_users),
                        "synthetic_seeds": left_values.shape[1],
                        "bootstrap_resamples": resamples,
                        "left_mean": observed_left, "right_mean": observed_right,
                        "delta_left_minus_right": observed_left - observed_right,
                        "ci95_lower": float(lower), "ci95_upper": float(upper),
                        "probability_delta_gt_zero": float((deltas > 0).mean()),
                        "ci_excludes_zero": bool(lower > 0 or upper < 0),
                    })
    return pd.DataFrame(rows)


def run(config_path: str, output_dir: str | Path | None = None) -> None:
    config_file = Path(config_path)
    config = load_yaml(config_file)
    experiment, protocol = config["experiment"], config["protocol"]
    output_root = Path(experiment["output_dir"])
    r0_dir, r1_dir = output_root / "r0", output_root / "r1"
    r2_dir = Path(output_dir) if output_dir is not None else output_root / "r2"
    r2_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []

    r0_manifest_path, r1_manifest_path = r0_dir / "r0_manifest.json", r1_dir / "r1_manifest.json"
    if not r0_manifest_path.exists() or not r1_manifest_path.exists():
        raise FileNotFoundError("R0 and R1 must pass before R2")
    r0 = json.loads(r0_manifest_path.read_text(encoding="utf-8"))
    r1 = json.loads(r1_manifest_path.read_text(encoding="utf-8"))
    add_check(checks, "r0_passed", r0.get("status") == "PASS", str(r0_manifest_path))
    add_check(checks, "r1_passed", r1.get("status") == "PASS", str(r1_manifest_path))
    add_check(checks, "config_unchanged_since_r0_r1",
              r0.get("config_sha256") == r1.get("config_sha256") == file_sha256(config_file),
              file_sha256(config_file))
    add_check(checks, "upstream_test_not_loaded",
              r0.get("test_events_materialized") is False
              and r1.get("test_queries_loaded") is False
              and r1.get("test_metrics_computed") is False,
              "R0/R1 manifests")

    queries = pd.read_parquet(r0_dir / "validation_queries.parquet")
    queries["query_timestamp"] = pd.to_datetime(queries.query_timestamp, utc=True)
    queries = queries[queries.evaluable].copy()
    catalog_frame = pd.read_parquet(r0_dir / "training_catalog.parquet")
    catalog = set(catalog_frame.item_id.astype(str))
    real_popularity = catalog_frame.set_index(
        catalog_frame.item_id.astype(str)
    ).training_interactions.astype(float)
    add_check(checks, "queries_unique_and_evaluable",
              not queries.query_id.duplicated().any() and bool(queries.evaluable.all()),
              f"queries={len(queries)}")
    validation_start = pd.to_datetime(protocol["validation_start"], utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    add_check(checks, "queries_validation_only", bool(queries.query_timestamp.between(
        validation_start, validation_end, inclusive="both").all()),
        f"range={queries.query_timestamp.min()}..{queries.query_timestamp.max()}")

    dataset_config = load_yaml(experiment["dataset_config"])
    raw, _ = load_b2b(dataset_config)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    development = analytical_order_items(raw[raw.timestamp <= validation_end].copy())
    del raw
    histories = histories_for_queries(development, queries)
    add_check(checks, "all_query_histories_strictly_prequery", all(
        (histories[str(q.query_id)].timestamp < q.query_timestamp).all()
        for q in queries.itertuples(index=False)
    ), f"histories={len(histories)}")
    add_check(checks, "test_window_sealed", True,
              "R2 loads development through validation_end only; no test path exists")

    frames, release_manifest_path = source_artifacts(config, catalog, checks)
    real = next(frame for variant, _, frame in frames if variant == "real_training")
    print("Fitting exact basket pair statistics on Real training ...", flush=True)
    real_stats = basket_pair_statistics(real)
    model_config = config["models"]["basket_item_knn"]
    k_values = list(map(int, model_config["neighbor_k"]))
    shrinkages = list(map(float, model_config["shrinkage"]))
    query_baskets = int(model_config["query_baskets"])
    real_fallback = global_popularity_scores(real)

    selection_parts, selection_user_parts = [], []
    for k in k_values:
        for shrinkage in shrinkages:
            print(f"Selecting on Real validation: k={k}, shrinkage={shrinkage:g}", flush=True)
            model = build_basket_item_knn(real_stats, k, shrinkage)
            evaluated, _ = evaluate_condition(
                model, "Real", "real_training", None, queries, histories, catalog,
                real_fallback, real_popularity, query_baskets,
                "repeat_allowed", k, shrinkage,
            )
            selection_parts.append({
                "neighbor_k": k, "shrinkage": shrinkage,
                "users": len(evaluated),
                "ndcg_at_10": float(evaluated.ndcg_at_10.mean()),
                "recall_at_10": float(evaluated.recall_at_10.mean()),
                "user_coverage": float(evaluated.model_candidate_available.mean()),
            })
            selection_user_parts.append(evaluated[[
                "query_id", "user_id", "cohort", "recall_at_10", "ndcg_at_10"
            ]].assign(neighbor_k=k, shrinkage=shrinkage))
    selection = pd.DataFrame(selection_parts).sort_values(
        ["ndcg_at_10", "recall_at_10", "shrinkage", "neighbor_k"],
        ascending=[False, False, False, True], kind="stable",
    ).reset_index(drop=True)
    selected_k = int(selection.iloc[0].neighbor_k)
    selected_shrinkage = float(selection.iloc[0].shrinkage)
    selection["selected"] = (
        (selection.neighbor_k == selected_k)
        & (selection.shrinkage == selected_shrinkage)
    )
    selection.to_csv(r2_dir / "item_knn_hyperparameter_selection.csv", index=False)
    selection_users = pd.concat(selection_user_parts, ignore_index=True)
    bootstrap_seed = int(config["uncertainty"]["bootstrap_seed"])
    bootstrap_resamples = int(config["uncertainty"]["bootstrap_resamples"])
    selection_stability = hyperparameter_selection_stability(
        selection_users, bootstrap_seed, bootstrap_resamples
    )
    selection_stability.to_csv(
        r2_dir / "item_knn_hyperparameter_stability.csv", index=False
    )
    add_check(checks, "hyperparameters_selected_on_real_validation_only", True,
              f"k={selected_k}, shrinkage={selected_shrinkage:g}")

    per_user_parts, examples, diagnostics = [], [], []
    for index, (variant, seed, frame) in enumerate(frames, 1):
        label = VARIANT_LABELS[variant]
        print(f"[{index}/{len(frames)}] Fitting Item-kNN: {label}, seed={seed}", flush=True)
        statistics = real_stats if variant == "real_training" else basket_pair_statistics(frame)
        model = build_basket_item_knn(statistics, selected_k, selected_shrinkage)
        fallback = global_popularity_scores(frame)
        diagnostics.append({
            "source": label, "variant": variant, "generator_seed": seed,
            "training_baskets": model.training_baskets,
            "training_items_with_support": len(model.basket_support),
            "observed_item_pairs": model.observed_pairs,
            "items_with_neighbors": len(model.neighbors),
            "neighbor_k": selected_k, "shrinkage": selected_shrinkage,
        })
        for task in ("repeat_allowed", "unseen_only"):
            evaluated, sample = evaluate_condition(
                model, label, variant, seed, queries, histories, catalog,
                fallback, real_popularity, query_baskets, task,
                selected_k, selected_shrinkage,
            )
            per_user_parts.append(evaluated)
            examples.extend(sample)

    per_user = pd.concat(per_user_parts, ignore_index=True)
    primary = per_user[per_user.task == "repeat_allowed"]
    expected_primary = len(queries) * len(frames)
    add_check(checks, "primary_result_cardinality", len(primary) == expected_primary,
              f"observed={len(primary)}, expected={expected_primary}")
    add_check(checks, "same_primary_validation_users_every_condition",
              primary.groupby(["variant", "generator_seed"], dropna=False)
              .query_id.nunique().eq(len(queries)).all(), f"users={len(queries)}")
    add_check(checks, "selected_configuration_transferred_unchanged",
              per_user.neighbor_k.eq(selected_k).all()
              and per_user.shrinkage.eq(selected_shrinkage).all()
              and per_user.context_baskets.eq(query_baskets).all(),
              f"k={selected_k}, shrinkage={selected_shrinkage:g}, baskets={query_baskets}")
    bounded = [column for column in per_user if column.startswith((
        "recall_", "ndcg_", "hit_rate_", "map_", "repeat_target_recall_",
        "novel_target_recall_",
    ))]
    add_check(checks, "all_accuracy_metrics_in_unit_interval", all(
        per_user[column].dropna().between(0, 1).all() for column in bounded
    ), f"metrics={len(bounded)}")
    add_check(checks, "all_rankings_full_unique_catalog", all(
        len(json.loads(value)) == len(set(json.loads(value))) == min(20, len(catalog))
        for value in per_user.top20_items
    ), f"rows={len(per_user)}")
    add_check(checks, "all_conditions_have_model_diagnostics",
              len(diagnostics) == len(frames), f"conditions={len(diagnostics)}")
    # Deterministic replay on the selected Real model and first query.
    replay_model = build_basket_item_knn(real_stats, selected_k, selected_shrinkage)
    first_query = queries.iloc[0]
    context = query_context_weights(
        histories[str(first_query.query_id)], first_query.query_timestamp, query_baskets
    )
    replay_a = item_knn_ranking(replay_model, context, catalog, real_fallback)[0]
    replay_b = item_knn_ranking(replay_model, context, catalog, real_fallback)[0]
    add_check(checks, "exact_deterministic_replay", replay_a == replay_b,
              str(first_query.query_id))

    checks_frame = pd.DataFrame(checks)
    checks_frame.to_csv(r2_dir / "r2_checks.csv", index=False)
    if (checks_frame.status == "FAIL").any():
        failures = checks_frame.loc[checks_frame.status == "FAIL", "check"].tolist()
        raise RuntimeError(f"R2 checks failed: {failures}")

    summary = aggregate(per_user, len(catalog))
    across_seeds, gaps = summarize_across_seeds(summary)
    paired_bootstrap = paired_two_level_bootstrap(
        per_user, bootstrap_seed + 1, bootstrap_resamples
    )
    per_user.to_parquet(r2_dir / "validation_metrics_by_user.parquet", index=False)
    summary.to_csv(r2_dir / "validation_metrics_summary.csv", index=False)
    across_seeds.to_csv(r2_dir / "validation_metrics_across_seeds.csv", index=False)
    gaps.to_csv(r2_dir / "validation_utility_gaps_from_real.csv", index=False)
    paired_bootstrap.to_csv(r2_dir / "paired_two_level_bootstrap.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(r2_dir / "item_knn_diagnostics.csv", index=False)
    pd.DataFrame(examples).to_csv(r2_dir / "ranking_examples.csv", index=False)
    selected = {
        "selection_source": "real_training_to_real_validation",
        "selection_metric": "ndcg_at_10",
        "tiebreaks": ["recall_at_10", "larger_shrinkage", "smaller_neighbor_k"],
        "grid_amendment": {
            "reason": "pilot selected the previous lower boundary k=20",
            "added_neighbor_k_before_confirmatory_run": [5, 10],
            "generator_results_not_used_to_select_grid": True,
        },
        "basket_item_knn": {
            "similarity": "binary_basket_cosine_times_co_support_over_co_support_plus_shrinkage",
            "neighbor_k": selected_k, "shrinkage": selected_shrinkage,
            "query_baskets": query_baskets,
            "fallback": "same_source_training_popularity",
        },
        "primary_task": "repeat_allowed",
        "secondary_task": "unseen_only",
        "transferred_unchanged_to_synthetic_sources": True,
        "test_used": False,
    }
    (r2_dir / "selected_hyperparameters.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )
    manifest = {
        "status": "PASS", "phase": "R2_basket_item_knn_validation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_file), "config_sha256": file_sha256(config_file),
        "r0_manifest_sha256": file_sha256(r0_manifest_path),
        "r1_manifest_sha256": file_sha256(r1_manifest_path),
        "release_manifest_sha256": file_sha256(release_manifest_path),
        "validation_users": len(queries), "catalog_items": len(catalog),
        "source_artifacts": len(frames),
        "selected_neighbor_k": selected_k,
        "selected_shrinkage": selected_shrinkage,
        "query_baskets": query_baskets,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": bootstrap_resamples,
        "grid_amendment": "added k=5 and k=10 after pilot boundary diagnosis",
        "test_queries_loaded": False, "test_metrics_computed": False,
        "outputs": {},
    }
    for path in sorted(r2_dir.iterdir()):
        if path.is_file() and path.name != "r2_manifest.json":
            manifest["outputs"][path.name] = {
                "sha256": file_sha256(path), "bytes": path.stat().st_size
            }
    (r2_dir / "r2_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "status": "PASS", "output_dir": str(r2_dir),
        "validation_users": len(queries), "source_artifacts": len(frames),
        "selected_neighbor_k": selected_k,
        "selected_shrinkage": selected_shrinkage,
        "test_status": "SEALED_NOT_EVALUATED",
    }, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Leakage-safe basket Item-kNN validation evaluation (R2)."
    )
    parser.add_argument(
        "--config", default="configs/experiments/b2b_recommender_protocol.yaml"
    )
    parser.add_argument(
        "--output-dir",
        help="Optional isolated R2 output directory for cross-platform replication.",
    )
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
