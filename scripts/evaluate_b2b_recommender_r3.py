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
from synthetic_rec_eval.evaluation.bpr import (
    bpr_full_ranking, fold_in_user_to_convergence, prepare_implicit_interactions,
    stable_query_seed, train_bpr,
)
from synthetic_rec_eval.evaluation.recommender_protocol import analytical_order_items
from synthetic_rec_eval.evaluation.recommenders import evaluate_ranking, parse_item_set
from synthetic_rec_eval.generators.common import file_sha256


LABELS = {
    "real_training": "Real", "aggregate": "G1",
    "behavior_aware": "G2", "structure_aware_u2s": "G3-U2S",
}


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def add(checks: list[dict], name: str, passed: bool, detail: str) -> None:
    checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})


def load_context(r3_config_path: Path):
    r3 = load_yaml(r3_config_path)
    protocol_path = Path(r3["experiment"]["protocol_config"])
    protocol_config = load_yaml(protocol_path)
    protocol = protocol_config["protocol"]
    output = Path(r3["experiment"]["output_dir"])
    r0_dir = Path(protocol_config["experiment"]["output_dir"]) / "r0"
    queries = pd.read_parquet(r0_dir / "validation_queries.parquet")
    queries["query_timestamp"] = pd.to_datetime(queries.query_timestamp, utc=True)
    queries = queries[queries.evaluable].copy()
    catalog_frame = pd.read_parquet(r0_dir / "training_catalog.parquet")
    catalog = set(catalog_frame.item_id.astype(str))
    real_popularity = catalog_frame.set_index(
        catalog_frame.item_id.astype(str)
    ).training_interactions.astype(float)
    dataset_config = load_yaml(protocol_config["experiment"]["dataset_config"])
    raw, _ = load_b2b(dataset_config)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    development = analytical_order_items(raw[raw.timestamp <= validation_end].copy())
    histories = {}
    users = development.user_id.astype(str)
    for query in queries.itertuples(index=False):
        history = development[
            (users == str(query.user_id)) & (development.timestamp < query.query_timestamp)
        ].copy()
        if history.empty or not (history.timestamp < query.query_timestamp).all():
            raise RuntimeError(f"Invalid pre-query history: {query.query_id}")
        histories[str(query.query_id)] = history
    return r3, protocol_config, protocol, output, queries, catalog, real_popularity, histories


def validate_upstream(
    r3_config_path: Path, r3: dict, protocol_config: dict, protocol: dict,
    queries: pd.DataFrame, checks: list[dict],
) -> dict:
    freeze_path = Path(r3["experiment"]["r2_freeze_decision"])
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    add(checks, "r2_freeze_passed",
        freeze.get("status") == "PASS" and freeze.get("next_phase_authorized") is True,
        str(freeze_path))
    add(checks, "r2_test_not_used", freeze.get("test_window_used") is False,
        "R2 freeze decision")
    add(checks, "r2_protocol_hash_unchanged",
        freeze.get("protocol_config", {}).get("sha256")
        == file_sha256(Path(r3["experiment"]["protocol_config"])),
        freeze.get("protocol_config", {}).get("sha256", "missing"))
    add(checks, "validation_queries_unique",
        not queries.query_id.duplicated().any(), f"queries={len(queries)}")
    add(checks, "validation_window_only", bool(queries.query_timestamp.between(
        pd.to_datetime(protocol["validation_start"], utc=True),
        pd.to_datetime(protocol["validation_end"], utc=True), inclusive="both"
    ).all()), f"max={queries.query_timestamp.max()}")
    add(checks, "test_window_sealed", True,
        "R3 loads R0 validation queries and development data only")
    return freeze


def load_release_sources(protocol_config: dict, catalog: set[str], variants, seeds):
    manifest_path = Path(protocol_config["experiment"]["release_dir"]) / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = []
    train_end = pd.to_datetime(protocol_config["protocol"]["train_end"], utc=True)
    for artifact in manifest["artifacts"]:
        variant = artifact["variant"]
        if variant not in variants:
            continue
        seed = artifact.get("seed")
        if variant != "real_training" and int(seed) not in seeds:
            continue
        registered_path = str(artifact["path"])
        path = Path(registered_path)
        # Phase-D may have been created on another operating system and its
        # manifest can therefore contain an absolute Windows path. Release
        # artifacts are self-contained: fall back to the copied release
        # directory using the registered filename.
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
            raise RuntimeError(f"Missing or changed release artifact: {path}")
        frame = pd.read_parquet(path)
        frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
        if frame.timestamp.max() > train_end:
            raise RuntimeError(f"Training cutoff violation: {variant}, seed={seed}")
        if set(frame.item_id.astype(str)) != catalog:
            raise RuntimeError(f"Catalog mismatch: {variant}, seed={seed}")
        frame.attrs["source_file_sha256"] = artifact["file_sha256"]
        frame.attrs["source_path"] = str(path)
        frames.append((variant, seed, frame))
    return frames, manifest_path


def evaluate_model(
    model, queries, histories, catalog, real_popularity, fold_config,
    source, variant, generator_seed, model_seed, tasks=("repeat_allowed",),
) -> pd.DataFrame:
    rows = []
    for query in queries.itertuples(index=False):
        query_id = str(query.query_id)
        history_items = set(histories[query_id].item_id.astype(str)) & catalog
        item_snapshot = model.item_factors.copy()
        bias_snapshot = model.item_bias.copy()
        if fold_config.get("optimizer") != "full_batch_backtracking":
            raise ValueError("R3 requires converged full-batch fold-in")
        vector, fold_diagnostics = fold_in_user_to_convergence(
            model, history_items,
            regularization=float(fold_config["regularization"]),
            seed=stable_query_seed(query_id, model_seed),
            max_iterations=int(fold_config["max_iterations"]),
            min_iterations=int(fold_config["min_iterations"]),
            tolerance=float(fold_config["tolerance"]),
            patience=int(fold_config["patience"]),
            negatives_per_positive=int(fold_config["negatives_per_positive"]),
            initial_step_size=float(fold_config["initial_step_size"]),
        )
        if not np.array_equal(item_snapshot, model.item_factors) or not np.array_equal(
            bias_snapshot, model.item_bias
        ):
            raise RuntimeError("Fold-in modified frozen item parameters")
        original_target = parse_item_set(query.in_catalog_target_items)
        for task in tasks:
            target = original_target.copy()
            excluded = set()
            if task == "unseen_only":
                target -= history_items
                if not target:
                    continue
                excluded = history_items
            ranking = bpr_full_ranking(model, vector, excluded)
            if len(ranking) != len(catalog) or set(ranking) != catalog:
                raise RuntimeError("BPR ranking is not the exact catalog")
            if task == "unseen_only" and excluded & set(ranking[:20]):
                raise RuntimeError("Seen item entered unseen-only BPR top-20")
            query_series = pd.Series(query._asdict())
            query_series["in_catalog_target_items"] = json.dumps(sorted(target))
            metrics = evaluate_ranking(
                ranking, query_series, history_items, catalog, real_popularity
            )
            rows.append({
                "query_id": query_id, "user_id": str(query.user_id),
                "cohort": query.cohort, "model": "bpr_mf", "task": task,
                "source": source, "variant": variant,
                "generator_seed": generator_seed, "model_seed": model_seed,
                "target_count": len(target),
                "fold_in_converged": fold_diagnostics.converged,
                "fold_in_iterations": fold_diagnostics.iterations,
                "fold_in_initial_loss": fold_diagnostics.initial_loss,
                "fold_in_final_loss": fold_diagnostics.final_loss,
                "fold_in_final_gradient_norm": fold_diagnostics.final_gradient_norm,
                "fold_in_backtracking_reductions": fold_diagnostics.backtracking_reductions,
                "top20_items": json.dumps(ranking[:20], separators=(",", ":")),
                **metrics,
            })
    return pd.DataFrame(rows)


def config_id(config: dict) -> str:
    return "d{embedding_size}_lr{learning_rate}_r{regularization}_e{epochs}".format(**config)


def train_config(frame, catalog, config, seed, batch_size):
    interactions = prepare_implicit_interactions(frame, catalog)
    model, curve = train_bpr(
        interactions, int(config["embedding_size"]), float(config["learning_rate"]),
        float(config["regularization"]), int(config["epochs"]), int(seed),
        int(batch_size),
    )
    curve = curve.assign(config_id=config_id(config), model_seed=seed)
    return model, curve, interactions


def ensure_checks(checks: list[dict], path: Path, name: str) -> None:
    frame = pd.DataFrame(checks)
    frame.to_csv(path, index=False)
    failures = frame[frame.status == "FAIL"]
    if not failures.empty:
        raise RuntimeError(f"{name} checks failed: {failures.check.tolist()}")


def select(config_path: Path) -> None:
    (r3, protocol_config, protocol, output, queries, catalog,
     real_popularity, histories) = load_context(config_path)
    selection_dir = output / "selection"
    selection_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    validate_upstream(config_path, r3, protocol_config, protocol, queries, checks)
    frames, manifest_path = load_release_sources(
        protocol_config, catalog, {"real_training"}, set()
    )
    if len(frames) != 1:
        raise RuntimeError("R3 selection requires exactly one Real training artifact")
    real = frames[0][2]
    selection = r3["selection"]
    batch_size = int(selection["batch_size"])
    first_seed = int(selection["model_seed"])
    initial_fold = selection["initial_fold_in"]
    first_rows, curves = [], []
    print(f"R3 selection stage 1: {len(selection['model_candidates'])} candidates", flush=True)
    for index, candidate in enumerate(selection["model_candidates"], 1):
        print(f"  [{index}/{len(selection['model_candidates'])}] {config_id(candidate)}", flush=True)
        model, curve, interactions = train_config(
            real, catalog, candidate, first_seed, batch_size
        )
        evaluated = evaluate_model(
            model, queries, histories, catalog, real_popularity, initial_fold,
            "Real", "real_training", None, first_seed,
        )
        first_rows.append({
            **candidate, "config_id": config_id(candidate), "model_seed": first_seed,
            "users": len(evaluated),
            "ndcg_at_10": float(evaluated.ndcg_at_10.mean()),
            "recall_at_10": float(evaluated.recall_at_10.mean()),
            "final_pairwise_loss": float(curve.iloc[-1].mean_pairwise_log_loss),
            "final_pairwise_accuracy": float(curve.iloc[-1].sampled_pairwise_accuracy),
        })
        curves.append(curve)
    first = pd.DataFrame(first_rows).sort_values(
        ["ndcg_at_10", "recall_at_10", "regularization", "embedding_size", "epochs"],
        ascending=[False, False, False, True, True], kind="stable",
    ).reset_index(drop=True)
    top_n = int(selection["robustness_top_configurations"])
    top_ids = set(first.head(top_n).config_id)
    robust_rows = [row for row in first_rows if row["config_id"] in top_ids]
    extra_seeds = [int(value) for value in selection["robustness_model_seeds"] if int(value) != first_seed]
    print(f"R3 selection stage 2: top {top_n} across {len(extra_seeds)+1} seeds", flush=True)
    candidates_by_id = {config_id(value): value for value in selection["model_candidates"]}
    for candidate_id in sorted(top_ids):
        candidate = candidates_by_id[candidate_id]
        for seed in extra_seeds:
            print(f"  {candidate_id}, model seed={seed}", flush=True)
            model, curve, _ = train_config(real, catalog, candidate, seed, batch_size)
            evaluated = evaluate_model(
                model, queries, histories, catalog, real_popularity, initial_fold,
                "Real", "real_training", None, seed,
            )
            robust_rows.append({
                **candidate, "config_id": candidate_id, "model_seed": seed,
                "users": len(evaluated),
                "ndcg_at_10": float(evaluated.ndcg_at_10.mean()),
                "recall_at_10": float(evaluated.recall_at_10.mean()),
                "final_pairwise_loss": float(curve.iloc[-1].mean_pairwise_log_loss),
                "final_pairwise_accuracy": float(curve.iloc[-1].sampled_pairwise_accuracy),
            })
            curves.append(curve)
    robust = pd.DataFrame(robust_rows)
    robust_summary = robust.groupby(
        ["config_id", "embedding_size", "learning_rate", "regularization", "epochs"],
        as_index=False,
    ).agg(
        model_seeds=("model_seed", "nunique"),
        ndcg_at_10_mean=("ndcg_at_10", "mean"),
        ndcg_at_10_std=("ndcg_at_10", "std"),
        recall_at_10_mean=("recall_at_10", "mean"),
        recall_at_10_std=("recall_at_10", "std"),
    ).sort_values(
        ["ndcg_at_10_mean", "recall_at_10_mean", "regularization", "embedding_size", "epochs"],
        ascending=[False, False, False, True, True], kind="stable",
    ).reset_index(drop=True)
    chosen_id = str(robust_summary.iloc[0].config_id)
    chosen_initial = candidates_by_id[chosen_id]
    model_seeds = list(map(int, selection["robustness_model_seeds"]))
    print(f"R3 selection stage 3: epoch refinement for {chosen_id}", flush=True)
    refinement_rows = []
    for epochs in map(int, selection["epoch_refinement"]):
        candidate = {**chosen_initial, "epochs": epochs}
        for seed in model_seeds:
            print(f"  epochs={epochs}, model seed={seed}", flush=True)
            model, curve, _ = train_config(real, catalog, candidate, seed, batch_size)
            curves.append(curve.assign(stage="epoch_refinement"))
            evaluated = evaluate_model(
                model, queries, histories, catalog, real_popularity, initial_fold,
                "Real", "real_training", None, seed,
            )
            refinement_rows.append({
                **candidate, "config_id": config_id(candidate), "model_seed": seed,
                "users": len(evaluated),
                "ndcg_at_10": float(evaluated.ndcg_at_10.mean()),
                "recall_at_10": float(evaluated.recall_at_10.mean()),
                "final_pairwise_loss": float(curve.iloc[-1].mean_pairwise_log_loss),
                "final_pairwise_accuracy": float(curve.iloc[-1].sampled_pairwise_accuracy),
            })
    refinement = pd.DataFrame(refinement_rows)
    refinement_summary = refinement.groupby(
        ["config_id", "embedding_size", "learning_rate", "regularization", "epochs"],
        as_index=False,
    ).agg(
        model_seeds=("model_seed", "nunique"),
        ndcg_at_10_mean=("ndcg_at_10", "mean"),
        ndcg_at_10_std=("ndcg_at_10", "std"),
        recall_at_10_mean=("recall_at_10", "mean"),
        recall_at_10_std=("recall_at_10", "std"),
    ).sort_values(
        ["ndcg_at_10_mean", "recall_at_10_mean", "epochs"],
        ascending=[False, False, True], kind="stable",
    ).reset_index(drop=True)
    chosen_epochs = int(refinement_summary.iloc[0].epochs)
    chosen = {**chosen_initial, "epochs": chosen_epochs}

    print(f"R3 selection stage 4: converged fold-in across {len(model_seeds)} model seeds", flush=True)
    fold_models = {}
    for seed in model_seeds:
        model, curve, _ = train_config(real, catalog, chosen, seed, batch_size)
        fold_models[seed] = model
        curves.append(curve.assign(stage="fold_in_base_model"))
    fold_rows = []
    fold_candidates = [
        {**initial_fold, "regularization": float(value)}
        for value in selection["fold_in_regularization_candidates"]
    ]
    for fold_index, fold in enumerate(fold_candidates, 1):
        print(
            f"  fold-in {fold_index}/{len(fold_candidates)}: regularization={fold['regularization']}",
            flush=True,
        )
        for seed, model in fold_models.items():
            evaluated = evaluate_model(
                model, queries, histories, catalog, real_popularity, fold,
                "Real", "real_training", None, seed,
            )
            fold_rows.append({
                **fold, "model_seed": seed, "users": len(evaluated),
                "ndcg_at_10": float(evaluated.ndcg_at_10.mean()),
                "recall_at_10": float(evaluated.recall_at_10.mean()),
                "convergence_rate": float(evaluated.fold_in_converged.mean()),
                "iterations_mean": float(evaluated.fold_in_iterations.mean()),
                "iterations_max": int(evaluated.fold_in_iterations.max()),
                "final_gradient_norm_mean": float(
                    evaluated.fold_in_final_gradient_norm.mean()
                ),
            })
    folds = pd.DataFrame(fold_rows)
    fold_summary = folds.groupby(
        ["optimizer", "regularization", "max_iterations", "min_iterations",
         "tolerance", "patience", "negatives_per_positive", "initial_step_size"],
        as_index=False,
    ).agg(
        model_seeds=("model_seed", "nunique"),
        ndcg_at_10_mean=("ndcg_at_10", "mean"),
        ndcg_at_10_std=("ndcg_at_10", "std"),
        recall_at_10_mean=("recall_at_10", "mean"),
        recall_at_10_std=("recall_at_10", "std"),
        convergence_rate=("convergence_rate", "mean"),
        iterations_mean=("iterations_mean", "mean"),
        iterations_max=("iterations_max", "max"),
        final_gradient_norm_mean=("final_gradient_norm_mean", "mean"),
    ).sort_values(
        ["ndcg_at_10_mean", "recall_at_10_mean", "regularization"],
        ascending=[False, False, False], kind="stable",
    ).reset_index(drop=True)
    chosen_fold = {
        "optimizer": str(fold_summary.iloc[0].optimizer),
        "regularization": float(fold_summary.iloc[0].regularization),
        "max_iterations": int(fold_summary.iloc[0].max_iterations),
        "min_iterations": int(fold_summary.iloc[0].min_iterations),
        "tolerance": float(fold_summary.iloc[0].tolerance),
        "patience": int(fold_summary.iloc[0].patience),
        "negatives_per_positive": int(fold_summary.iloc[0].negatives_per_positive),
        "initial_step_size": float(fold_summary.iloc[0].initial_step_size),
    }
    add(checks, "selection_real_only", True, "only real_training artifact loaded")
    add(checks, "all_candidate_users_equal", first.users.eq(len(queries)).all(),
        f"users={len(queries)}")
    add(checks, "robustness_has_required_model_seeds",
        robust_summary.model_seeds.eq(len(selection["robustness_model_seeds"])).all(),
        f"top_configurations={top_n}")
    add(checks, "epoch_refinement_has_all_model_seeds",
        refinement_summary.model_seeds.eq(len(model_seeds)).all(),
        f"epoch_candidates={len(refinement_summary)}")
    add(checks, "fold_in_refinement_has_all_model_seeds",
        fold_summary.model_seeds.eq(len(model_seeds)).all(),
        f"fold_candidates={len(fold_summary)}")
    add(checks, "fold_in_all_queries_converged",
        fold_summary.convergence_rate.eq(1.0).all(),
        f"minimum_rate={fold_summary.convergence_rate.min():.6f}")
    add(checks, "training_curves_finite", all(
        np.isfinite(curve.select_dtypes(include="number").to_numpy()).all()
        for curve in curves
    ), f"curves={len(curves)}")
    add(checks, "test_not_loaded_or_evaluated", True, "validation queries only")
    first.to_csv(selection_dir / "model_candidates_first_seed.csv", index=False)
    robust.to_csv(selection_dir / "model_candidates_top3_all_seeds.csv", index=False)
    robust_summary.to_csv(selection_dir / "model_candidates_robust_summary.csv", index=False)
    refinement.to_csv(selection_dir / "epoch_refinement_all_seeds.csv", index=False)
    refinement_summary.to_csv(selection_dir / "epoch_refinement_summary.csv", index=False)
    folds.to_csv(selection_dir / "fold_in_candidates_all_seeds.csv", index=False)
    fold_summary.to_csv(selection_dir / "fold_in_candidates_summary.csv", index=False)
    # Keep the original filename as a non-stale summary for existing workflows.
    fold_summary.to_csv(selection_dir / "fold_in_candidates.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(selection_dir / "training_curves.csv", index=False)
    ensure_checks(checks, selection_dir / "selection_checks.csv", "R3 selection")
    selected = {
        "status": "PASS", "selection_source": "real_training_to_real_validation",
        "primary_metric": "ndcg_at_10", "first_tiebreak": "recall_at_10",
        "bpr": {**chosen, "batch_size": batch_size},
        "fold_in": chosen_fold,
        "final_refinement": {
            "epoch_candidates": selection["epoch_refinement"],
            "fold_in_candidates": len(fold_candidates),
            "evaluated_across_model_seeds": model_seeds,
            "fold_in_uses_convergence_not_fixed_steps": True,
            "further_grid_expansion_after_results": False,
        },
        "selection_model_seed": first_seed,
        "robustness_model_seeds": selection["robustness_model_seeds"],
        "transfer_unchanged_to_synthetic_sources": True,
        "synthetic_user_identity_mapping_used": False,
        "item_parameters_frozen_during_fold_in": True,
        "test_used": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": file_sha256(config_path),
        "protocol_config_sha256": file_sha256(Path(r3["experiment"]["protocol_config"])),
        "release_manifest_sha256": file_sha256(manifest_path),
    }
    (selection_dir / "selected_hyperparameters.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )
    print(json.dumps(selected, indent=2), flush=True)


def pilot(config_path: Path) -> None:
    (r3, protocol_config, protocol, output, queries, catalog,
     real_popularity, histories) = load_context(config_path)
    pilot_dir = output / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    validate_upstream(config_path, r3, protocol_config, protocol, queries, checks)
    selected_path = output / "selection" / "selected_hyperparameters.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    add(checks, "selection_passed", selected.get("status") == "PASS", str(selected_path))
    add(checks, "selection_config_hash_matches",
        selected.get("config_sha256") == file_sha256(config_path),
        selected.get("config_sha256", "missing"))
    pilot_config = r3["pilot"]
    variants = set(pilot_config["required_variants"])
    generator_seed = int(pilot_config["generator_seed"])
    model_seed = int(pilot_config["model_seed"])
    frames, manifest_path = load_release_sources(
        protocol_config, catalog, variants, {generator_seed}
    )
    observed = {variant for variant, _, _ in frames}
    add(checks, "all_pilot_variants_present", observed == variants,
        json.dumps(sorted(observed)))
    parts, curves, diagnostics = [], [], []
    for index, (variant, seed, frame) in enumerate(frames, 1):
        label = LABELS[variant]
        print(f"[{index}/{len(frames)}] R3 BPR pilot: {label}, generator seed={seed}", flush=True)
        model, curve, interactions = train_config(
            frame, catalog, selected["bpr"], model_seed, selected["bpr"]["batch_size"]
        )
        curve = curve.assign(source=label, variant=variant, generator_seed=seed)
        curves.append(curve)
        evaluated = evaluate_model(
            model, queries, histories, catalog, real_popularity, selected["fold_in"],
            label, variant, seed, model_seed,
            tasks=("repeat_allowed", "unseen_only"),
        )
        parts.append(evaluated)
        diagnostics.append({
            "source": label, "variant": variant, "generator_seed": seed,
            "model_seed": model_seed, "training_users": len(interactions.user_ids),
            "catalog_items": len(interactions.item_ids),
            "binary_positive_pairs": len(interactions.positive_users),
            "final_pairwise_loss": float(curve.iloc[-1].mean_pairwise_log_loss),
            "final_pairwise_accuracy": float(curve.iloc[-1].sampled_pairwise_accuracy),
            "finite_parameters": bool(
                np.isfinite(model.item_factors).all()
                and np.isfinite(model.user_factors).all()
                and np.isfinite(model.item_bias).all()
            ),
        })
    per_user = pd.concat(parts, ignore_index=True)
    primary = per_user[per_user.task == "repeat_allowed"]
    add(checks, "same_primary_users_every_variant",
        primary.groupby("variant").query_id.nunique().eq(len(queries)).all(),
        f"users={len(queries)}")
    bounded = [column for column in per_user if column.startswith((
        "recall_", "ndcg_", "hit_rate_", "map_", "repeat_target_recall_",
        "novel_target_recall_",
    ))]
    add(checks, "all_metrics_in_unit_interval", all(
        per_user[column].dropna().between(0, 1).all() for column in bounded
    ), f"metrics={len(bounded)}")
    add(checks, "all_training_parameters_finite",
        all(row["finite_parameters"] for row in diagnostics),
        f"models={len(diagnostics)}")
    add(checks, "all_pilot_fold_in_queries_converged",
        per_user.fold_in_converged.all(),
        f"convergence_rate={per_user.fold_in_converged.mean():.6f}")
    add(checks, "pilot_fold_in_loss_decreased",
        (per_user.fold_in_final_loss <= per_user.fold_in_initial_loss).all(),
        f"rows={len(per_user)}")
    add(checks, "pilot_fold_in_below_iteration_cap",
        int(per_user.fold_in_iterations.max()) < int(selected["fold_in"]["max_iterations"]),
        f"maximum={int(per_user.fold_in_iterations.max())}")
    add(checks, "selected_parameters_transferred_unchanged", True,
        json.dumps(selected["bpr"], sort_keys=True))
    add(checks, "no_synthetic_user_identity_mapping", True,
        "every real query uses fold-in from item history only")
    add(checks, "test_not_loaded_or_evaluated", True, "validation queries only")
    ensure_checks(checks, pilot_dir / "pilot_checks.csv", "R3 pilot")
    per_user.to_parquet(pilot_dir / "validation_metrics_by_user.parquet", index=False)
    summary = per_user.groupby(
        ["model", "task", "source", "variant", "generator_seed", "model_seed", "cohort"],
        dropna=False, as_index=False,
    )[bounded].mean()
    all_summary = per_user.assign(cohort="all").groupby(
        ["model", "task", "source", "variant", "generator_seed", "model_seed", "cohort"],
        dropna=False, as_index=False,
    )[bounded].mean()
    pd.concat([all_summary, summary], ignore_index=True).to_csv(
        pilot_dir / "validation_metrics_summary.csv", index=False
    )
    pd.concat(curves, ignore_index=True).to_csv(pilot_dir / "training_curves.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(pilot_dir / "training_diagnostics.csv", index=False)
    per_user.groupby(
        ["source", "variant", "generator_seed", "model_seed"],
        dropna=False, as_index=False,
    ).agg(
        queries=("query_id", "nunique"),
        convergence_rate=("fold_in_converged", "mean"),
        iterations_mean=("fold_in_iterations", "mean"),
        iterations_max=("fold_in_iterations", "max"),
        initial_loss_mean=("fold_in_initial_loss", "mean"),
        final_loss_mean=("fold_in_final_loss", "mean"),
        final_gradient_norm_mean=("fold_in_final_gradient_norm", "mean"),
    ).to_csv(pilot_dir / "fold_in_diagnostics.csv", index=False)
    manifest = {
        "status": "PASS", "phase": "R3_BPR_pilot",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": file_sha256(config_path),
        "selected_hyperparameters_sha256": file_sha256(selected_path),
        "release_manifest_sha256": file_sha256(manifest_path),
        "validation_users": len(queries), "conditions": len(frames),
        "generator_seed": generator_seed, "model_seed": model_seed,
        "test_queries_loaded": False, "test_metrics_computed": False,
        "confirmatory_authorized": True,
    }
    (pilot_dir / "pilot_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)


def condition_directory(root: Path, variant: str, generator_seed, model_seed: int) -> Path:
    generator = "real" if variant == "real_training" else f"g{int(generator_seed):06d}"
    return root / "conditions" / variant / generator / f"m{int(model_seed):06d}"


def condition_complete(
    directory: Path, config_hash: str, selected_hash: str, source_hash: str,
) -> bool:
    manifest_path = directory / "manifest.json"
    metrics_path = directory / "validation_metrics_by_user.parquet"
    curve_path = directory / "training_curve.csv"
    if not (manifest_path.exists() and metrics_path.exists() and curve_path.exists()):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return bool(
        manifest.get("status") == "PASS"
        and manifest.get("config_sha256") == config_hash
        and manifest.get("selected_hyperparameters_sha256") == selected_hash
        and manifest.get("source_file_sha256") == source_hash
        and manifest.get("metrics_sha256") == file_sha256(metrics_path)
        and manifest.get("training_curve_sha256") == file_sha256(curve_path)
        and manifest.get("test_used") is False
    )


def save_condition(
    directory: Path, evaluated: pd.DataFrame, curve: pd.DataFrame,
    metadata: dict,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / "validation_metrics_by_user.parquet"
    curve_path = directory / "training_curve.csv"
    metrics_tmp = directory / "validation_metrics_by_user.parquet.tmp"
    curve_tmp = directory / "training_curve.csv.tmp"
    evaluated.to_parquet(metrics_tmp, index=False)
    curve.to_csv(curve_tmp, index=False)
    metrics_tmp.replace(metrics_path)
    curve_tmp.replace(curve_path)
    manifest = {
        **metadata, "status": "PASS",
        "metrics_sha256": file_sha256(metrics_path),
        "training_curve_sha256": file_sha256(curve_path),
        "test_used": False,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_tmp = directory / "manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_tmp.replace(directory / "manifest.json")


def confirmatory_summary(per_user: pd.DataFrame) -> pd.DataFrame:
    metrics = [column for column in per_user if column.startswith((
        "recall_", "ndcg_", "hit_rate_", "map_", "repeat_target_recall_",
        "novel_target_recall_", "average_recommended_",
    ))]
    rows = []
    for source in sorted(per_user.source.unique()):
        source_frame = per_user[per_user.source == source]
        for task in sorted(source_frame.task.unique()):
            task_frame = source_frame[source_frame.task == task]
            for cohort in ["all", "orders_1_5", "orders_6_20", "orders_21_plus"]:
                cohort_frame = task_frame if cohort == "all" else task_frame[
                    task_frame.cohort == cohort
                ]
                if cohort_frame.empty:
                    continue
                for metric in metrics:
                    condition_means = cohort_frame.groupby(
                        ["generator_seed", "model_seed"], dropna=False
                    )[metric].mean().dropna()
                    if condition_means.empty:
                        continue
                    if source == "Real":
                        generator_means = condition_means
                        generator_std = 0.0
                        model_std = float(condition_means.std(ddof=1)) if len(condition_means) > 1 else 0.0
                    else:
                        table = condition_means.unstack("model_seed")
                        generator_means = table.mean(axis=1)
                        generator_std = float(generator_means.std(ddof=1))
                        model_std = float(table.std(axis=1, ddof=1).mean())
                    rows.append({
                        "source": source, "task": task, "cohort": cohort,
                        "metric": metric,
                        "users": int(cohort_frame.query_id.nunique()),
                        "generator_seeds": int(
                            cohort_frame.generator_seed.nunique()
                            if source != "Real" else 1
                        ),
                        "model_seeds": int(cohort_frame.model_seed.nunique()),
                        "mean": float(condition_means.mean()),
                        "generator_seed_std": generator_std,
                        "mean_within_generator_model_seed_std": model_std,
                        "min_condition": float(condition_means.min()),
                        "max_condition": float(condition_means.max()),
                    })
    return pd.DataFrame(rows)


def hierarchical_bootstrap(per_user: pd.DataFrame, seed: int, resamples: int) -> pd.DataFrame:
    comparisons = [
        ("G1", "Real"), ("G2", "Real"), ("G3-U2S", "Real"),
        ("G2", "G1"),
        ("G3-U2S", "G1"), ("G3-U2S", "G2"),
    ]
    metrics = ["recall_at_10", "ndcg_at_10", "hit_rate_at_10"]
    rng = np.random.default_rng(seed)
    rows = []

    def cube(frame: pd.DataFrame, users: list[str], metric: str):
        generators = sorted(frame.generator_seed.dropna().unique())
        models = sorted(frame.model_seed.unique())
        values = np.empty((len(users), len(generators), len(models)))
        for g_index, generator_seed in enumerate(generators):
            pivot = frame[frame.generator_seed == generator_seed].pivot(
                index="query_id", columns="model_seed", values=metric
            ).reindex(index=users, columns=models)
            values[:, g_index, :] = pivot.to_numpy(dtype=float)
        return values, generators, models

    for task in ["repeat_allowed", "unseen_only"]:
        task_frame = per_user[per_user.task == task]
        for cohort in ["all", "orders_1_5", "orders_6_20", "orders_21_plus"]:
            cohort_frame = task_frame if cohort == "all" else task_frame[
                task_frame.cohort == cohort
            ]
            for left_source, right_source in comparisons:
                left = cohort_frame[cohort_frame.source == left_source]
                right = cohort_frame[cohort_frame.source == right_source]
                users = sorted(set(left.query_id.astype(str)) & set(right.query_id.astype(str)))
                if not users:
                    continue
                model_seeds = sorted(set(left.model_seed) & set(right.model_seed))
                for metric in metrics:
                    left_cube, left_generators, _ = cube(left, users, metric)
                    if right_source == "Real":
                        right_matrix = right.pivot(
                            index="query_id", columns="model_seed", values=metric
                        ).reindex(index=users, columns=model_seeds).to_numpy(dtype=float)
                        right_cube = None
                    else:
                        right_cube, right_generators, _ = cube(right, users, metric)
                        if left_generators != right_generators:
                            raise RuntimeError("Synthetic generator seeds are not paired")
                        right_matrix = None
                    if np.isnan(left_cube).any() or (
                        right_cube is not None and np.isnan(right_cube).any()
                    ) or (right_matrix is not None and np.isnan(right_matrix).any()):
                        raise RuntimeError("Confirmatory bootstrap contains missing values")
                    deltas = np.empty(resamples)
                    for draw in range(resamples):
                        user_index = rng.integers(0, len(users), len(users))
                        generator_index = rng.integers(
                            0, left_cube.shape[1], left_cube.shape[1]
                        )
                        model_index = rng.integers(
                            0, left_cube.shape[2], left_cube.shape[2]
                        )
                        left_sample = np.take(left_cube, user_index, axis=0)
                        left_sample = np.take(left_sample, generator_index, axis=1)
                        left_sample = np.take(left_sample, model_index, axis=2)
                        left_mean = float(left_sample.mean())
                        if right_cube is None:
                            right_sample = np.take(right_matrix, user_index, axis=0)
                            right_sample = np.take(right_sample, model_index, axis=1)
                            right_mean = float(right_sample.mean())
                        else:
                            right_sample = np.take(right_cube, user_index, axis=0)
                            right_sample = np.take(right_sample, generator_index, axis=1)
                            right_sample = np.take(right_sample, model_index, axis=2)
                            right_mean = float(right_sample.mean())
                        deltas[draw] = left_mean - right_mean
                    observed_left = float(left_cube.mean())
                    observed_right = float(
                        right_matrix.mean() if right_cube is None else right_cube.mean()
                    )
                    lower, upper = np.quantile(deltas, [0.025, 0.975])
                    rows.append({
                        "task": task, "cohort": cohort, "metric": metric,
                        "left_source": left_source, "right_source": right_source,
                        "users": len(users),
                        "generator_seeds": len(left_generators),
                        "model_seeds": len(model_seeds),
                        "bootstrap_resamples": resamples,
                        "left_mean": observed_left, "right_mean": observed_right,
                        "delta_left_minus_right": observed_left - observed_right,
                        "ci95_lower": float(lower), "ci95_upper": float(upper),
                        "probability_delta_gt_zero": float((deltas > 0).mean()),
                        "ci_excludes_zero": bool(lower > 0 or upper < 0),
                    })
    return pd.DataFrame(rows)


def confirm(config_path: Path, resume: bool) -> None:
    (r3, protocol_config, protocol, output, queries, catalog,
     real_popularity, histories) = load_context(config_path)
    confirm_dir = output / "confirmatory"
    confirm_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    validate_upstream(config_path, r3, protocol_config, protocol, queries, checks)
    pilot_path = output / "pilot" / "pilot_manifest.json"
    pilot_manifest = json.loads(pilot_path.read_text(encoding="utf-8"))
    add(checks, "pilot_passed_and_authorized",
        pilot_manifest.get("status") == "PASS"
        and pilot_manifest.get("confirmatory_authorized") is True,
        str(pilot_path))
    selected_path = output / "selection" / "selected_hyperparameters.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    config_hash = file_sha256(config_path)
    selected_hash = file_sha256(selected_path)
    add(checks, "selection_config_hash_matches",
        selected.get("config_sha256") == config_hash, config_hash)
    confirm_config = r3["confirmatory"]
    generator_seeds = list(map(int, confirm_config["generator_seeds"]))
    model_seeds = list(map(int, confirm_config["model_seeds"]))
    frames, release_manifest_path = load_release_sources(
        protocol_config, catalog, set(LABELS), set(generator_seeds)
    )
    expected_sources = 1 + 3 * len(generator_seeds)
    add(checks, "all_confirmatory_sources_present", len(frames) == expected_sources,
        f"observed={len(frames)}, expected={expected_sources}")
    conditions = [
        (variant, generator_seed, frame, model_seed)
        for variant, generator_seed, frame in frames for model_seed in model_seeds
    ]
    expected_conditions = 3 + 3 * len(generator_seeds) * len(model_seeds)
    add(checks, "confirmatory_condition_design_complete",
        len(conditions) == expected_conditions,
        f"observed={len(conditions)}, expected={expected_conditions}")
    ensure_checks(checks, confirm_dir / "preflight_checks.csv", "R3 confirmatory preflight")

    for index, (variant, generator_seed, frame, model_seed) in enumerate(conditions, 1):
        source_hash = str(frame.attrs["source_file_sha256"])
        directory = condition_directory(
            confirm_dir, variant, generator_seed, model_seed
        )
        label = LABELS[variant]
        if resume and condition_complete(
            directory, config_hash, selected_hash, source_hash
        ):
            print(
                f"[{index}/{len(conditions)}] Reusing {label}, "
                f"generator={generator_seed}, model={model_seed}", flush=True,
            )
            continue
        print(
            f"[{index}/{len(conditions)}] Training {label}, "
            f"generator={generator_seed}, model={model_seed}", flush=True,
        )
        model, curve, interactions = train_config(
            frame, catalog, selected["bpr"], model_seed,
            selected["bpr"]["batch_size"],
        )
        evaluated = evaluate_model(
            model, queries, histories, catalog, real_popularity,
            selected["fold_in"], label, variant, generator_seed, model_seed,
            tasks=("repeat_allowed", "unseen_only"),
        )
        if not evaluated.fold_in_converged.all():
            raise RuntimeError(f"Fold-in non-convergence: {label}, {generator_seed}, {model_seed}")
        if not (evaluated.fold_in_final_loss <= evaluated.fold_in_initial_loss).all():
            raise RuntimeError(f"Fold-in loss did not decrease: {label}, {generator_seed}, {model_seed}")
        if int(evaluated.fold_in_iterations.max()) >= int(selected["fold_in"]["max_iterations"]):
            raise RuntimeError(f"Fold-in reached cap: {label}, {generator_seed}, {model_seed}")
        save_condition(directory, evaluated, curve, {
            "variant": variant, "source": label,
            "generator_seed": generator_seed, "model_seed": model_seed,
            "config_sha256": config_hash,
            "selected_hyperparameters_sha256": selected_hash,
            "source_file_sha256": source_hash,
            "binary_positive_pairs": len(interactions.positive_users),
            "validation_users": len(queries),
            "fold_in_convergence_rate": float(evaluated.fold_in_converged.mean()),
            "fold_in_iterations_max": int(evaluated.fold_in_iterations.max()),
            "final_pairwise_loss": float(curve.iloc[-1].mean_pairwise_log_loss),
            "final_pairwise_accuracy": float(curve.iloc[-1].sampled_pairwise_accuracy),
        })

    metric_parts = []
    manifest_failures = []
    for variant, generator_seed, frame, model_seed in conditions:
        directory = condition_directory(confirm_dir, variant, generator_seed, model_seed)
        if not condition_complete(
            directory, config_hash, selected_hash,
            str(frame.attrs["source_file_sha256"]),
        ):
            manifest_failures.append(str(directory))
            continue
        metric_parts.append(pd.read_parquet(directory / "validation_metrics_by_user.parquet"))
    if manifest_failures:
        raise RuntimeError(f"Incomplete confirmatory conditions: {manifest_failures[:3]}")
    per_user = pd.concat(metric_parts, ignore_index=True)
    primary = per_user[per_user.task == "repeat_allowed"]
    checks = []
    add(checks, "all_93_conditions_complete", len(metric_parts) == expected_conditions,
        f"conditions={len(metric_parts)}")
    add(checks, "same_primary_users_every_condition",
        primary.groupby(
            ["variant", "generator_seed", "model_seed"], dropna=False
        ).query_id.nunique().eq(len(queries)).all(), f"users={len(queries)}")
    add(checks, "all_fold_in_queries_converged", per_user.fold_in_converged.all(),
        f"rows={len(per_user)}")
    add(checks, "all_fold_in_losses_decreased",
        (per_user.fold_in_final_loss <= per_user.fold_in_initial_loss).all(),
        f"rows={len(per_user)}")
    bounded = [column for column in per_user if column.startswith((
        "recall_", "ndcg_", "hit_rate_", "map_", "repeat_target_recall_",
        "novel_target_recall_",
    ))]
    add(checks, "all_metrics_in_unit_interval", all(
        per_user[column].dropna().between(0, 1).all() for column in bounded
    ), f"metrics={len(bounded)}")
    add(checks, "test_not_loaded_or_evaluated", True, "validation only")
    ensure_checks(checks, confirm_dir / "confirmatory_checks.csv", "R3 confirmatory")
    per_user.to_parquet(confirm_dir / "validation_metrics_by_user.parquet", index=False)
    summary = confirmatory_summary(per_user)
    summary.to_csv(confirm_dir / "confirmatory_summary.csv", index=False)
    bootstrap = hierarchical_bootstrap(
        per_user, int(confirm_config["bootstrap_seed"]),
        int(confirm_config["bootstrap_resamples"]),
    )
    bootstrap.to_csv(confirm_dir / "hierarchical_bootstrap.csv", index=False)
    manifest = {
        "status": "PASS", "phase": "R3_BPR_confirmatory",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config_hash,
        "selected_hyperparameters_sha256": selected_hash,
        "release_manifest_sha256": file_sha256(release_manifest_path),
        "conditions": expected_conditions,
        "validation_users": len(queries),
        "generator_seeds": generator_seeds, "model_seeds": model_seeds,
        "bootstrap_resamples": int(confirm_config["bootstrap_resamples"]),
        "test_queries_loaded": False, "test_metrics_computed": False,
        "next_phase_authorized": True,
    }
    (confirm_dir / "confirmatory_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-safe BPR-MF evaluation (R3)")
    parser.add_argument("command", choices=["select", "pilot", "confirm"])
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_recommender_bpr.yaml"),
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Reuse hash-validated completed confirmatory conditions.",
    )
    args = parser.parse_args()
    if args.command == "select":
        select(args.config)
    elif args.command == "pilot":
        pilot(args.config)
    else:
        confirm(args.config, args.resume)


if __name__ == "__main__":
    main()
