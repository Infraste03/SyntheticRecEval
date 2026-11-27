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
from synthetic_rec_eval.evaluation.fidelity_utility_alignment import benjamini_hochberg
from synthetic_rec_eval.evaluation.item_knn import basket_pair_statistics, build_basket_item_knn
from synthetic_rec_eval.evaluation.mechanism_stress import (
    decouple_user_basket_profiles, derive_seed, permute_order_timestamps,
    rewire_basket_items, stress_invariants,
)
from synthetic_rec_eval.evaluation.recommender_protocol import analytical_order_items
from synthetic_rec_eval.evaluation.recommenders import (
    global_popularity_scores, recency_popularity_scores,
)
from synthetic_rec_eval.evaluation.tifu_knn import fit_tifu_knn
from synthetic_rec_eval.generators.common import file_sha256
from evaluate_b2b_recommender_r2 import evaluate_condition as evaluate_item_knn
from evaluate_b2b_recommender_r3 import evaluate_model as evaluate_bpr, train_config
from evaluate_b2b_recommender_r4 import evaluate_model as evaluate_tifu
from run_b2b_final_test import baseline_evaluation, histories_for_queries


MECHANISMS = ("control", "user_profile_decoupling", "temporal_permutation", "basket_rewiring")


def load_yaml(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def portable_artifact(manifest_path: Path, stored: str) -> Path:
    original = Path(stored.replace("\\", "/"))
    candidate = manifest_path.parent / original.parent.name / original.name
    if candidate.exists():
        return candidate
    candidate = manifest_path.parent / original.name
    return candidate


def load_source(config: dict, seed: int, catalog: set[str]) -> pd.DataFrame:
    manifest_path = Path(config["experiment"]["release_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    matches = [row for row in manifest["artifacts"] if (
        row["variant"] == config["experiment"]["source_variant"]
        and row.get("seed") == seed
    )]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one frozen G3-U2S artifact for seed={seed}")
    entry = matches[0]
    path = portable_artifact(manifest_path, entry["path"])
    if not path.exists() or file_sha256(path) != entry["file_sha256"]:
        raise RuntimeError(f"Missing or modified frozen artifact: {path}")
    frame = pd.read_parquet(path)
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    if set(frame.item_id.astype(str)) != catalog:
        raise RuntimeError(f"Catalog mismatch for frozen seed={seed}")
    return frame


def transform(frame: pd.DataFrame, mechanism: str, seed: int, config: dict) -> pd.DataFrame:
    if mechanism == "control":
        return frame.copy()
    derived = derive_seed(seed, mechanism)
    if mechanism == "user_profile_decoupling":
        return decouple_user_basket_profiles(frame, derived)
    if mechanism == "temporal_permutation":
        return permute_order_timestamps(frame, derived)
    if mechanism == "basket_rewiring":
        attempts = int(config["mechanisms"][mechanism]["attempts_per_row"])
        return rewire_basket_items(frame, derived, attempts)
    raise ValueError(mechanism)


def audit_transformation(original, transformed, mechanism, config) -> dict:
    if mechanism == "control":
        return {
            "mechanism": mechanism, "status": "PASS",
            "exact_frame_identity": bool(original.equals(transformed)),
        }
    values = stress_invariants(original, transformed, mechanism)
    booleans = [value for value in values.values() if isinstance(value, (bool, np.bool_))]
    passed = all(booleans)
    specification = config["mechanisms"][mechanism]
    if "minimum_changed_order_item_fraction" in specification:
        passed &= values["changed_order_item_fraction"] >= float(
            specification["minimum_changed_order_item_fraction"]
        )
    if "minimum_changed_order_timestamp_fraction" in specification:
        passed &= values["changed_order_timestamp_fraction"] >= float(
            specification["minimum_changed_order_timestamp_fraction"]
        )
    if "maximum_edge_jaccard" in specification:
        passed &= values["edge_jaccard"] <= float(specification["maximum_edge_jaccard"])
    return {"mechanism": mechanism, "status": "PASS" if passed else "FAIL", **values}


def context(config: dict):
    if config["experiment"].get("test_data_permitted") is not False:
        raise RuntimeError("Stress protocol must forbid test data")
    protocol = load_yaml(config["experiment"]["protocol_config"])
    r0 = Path(protocol["experiment"]["output_dir"]) / "r0"
    r0_manifest = json.loads((r0 / "r0_manifest.json").read_text(encoding="utf-8"))
    if r0_manifest.get("status") != "PASS" or r0_manifest.get("test_events_materialized") is not False:
        raise RuntimeError("R0 validation lock is not valid")
    queries = pd.read_parquet(r0 / "validation_queries.parquet")
    queries["query_timestamp"] = pd.to_datetime(queries.query_timestamp, utc=True)
    queries = queries[queries.evaluable].copy()
    catalog_frame = pd.read_parquet(r0 / "training_catalog.parquet")
    catalog = set(catalog_frame.item_id.astype(str))
    dataset = load_yaml(protocol["experiment"]["dataset_config"])
    raw, _ = load_b2b(dataset)
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    validation_end = pd.to_datetime(protocol["protocol"]["validation_end"], utc=True)
    development = analytical_order_items(raw[raw.timestamp <= validation_end].copy())
    del raw
    histories = histories_for_queries(development, queries)
    catalog_histories = {
        query_id: history[history.item_id.astype(str).isin(catalog)].copy()
        for query_id, history in histories.items()
    }
    release_manifest = Path(config["experiment"]["release_manifest"])
    release = json.loads(release_manifest.read_text(encoding="utf-8"))
    real_entry = next(row for row in release["artifacts"] if row["variant"] == "real_training")
    real_path = portable_artifact(release_manifest, real_entry["path"])
    if file_sha256(real_path) != real_entry["file_sha256"]:
        raise RuntimeError("Real training artifact changed")
    real = pd.read_parquet(real_path)
    real_popularity = global_popularity_scores(real).reindex(sorted(catalog), fill_value=0.0)
    return protocol, queries, catalog, histories, catalog_histories, real_popularity


def condition_key(metadata: dict) -> str:
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:20]


def save_condition(directory: Path, metadata: dict, build, resume: bool) -> Path:
    key = condition_key(metadata)
    data_path, meta_path = directory / f"{key}.parquet", directory / f"{key}.json"
    if resume and data_path.exists() and meta_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved.get("condition") == metadata:
            return data_path
    frame = build()
    if frame.empty or frame.query_id.nunique() == 0:
        raise RuntimeError(f"Empty stress condition: {metadata}")
    temporary = data_path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(data_path)
    meta_path.write_text(json.dumps({
        "condition": metadata, "rows": len(frame),
        "queries": int(frame.query_id.nunique()),
    }, indent=2), encoding="utf-8")
    return data_path


def summarize(per_user: pd.DataFrame) -> pd.DataFrame:
    metrics = ["recall_at_10", "ndcg_at_10", "hit_rate_at_10", "map_at_10"]
    rows = []
    for keys, group in per_user.groupby(
        ["model", "mechanism", "generator_seed", "model_seed"], dropna=False
    ):
        row = dict(zip(["model", "mechanism", "generator_seed", "model_seed"], keys))
        row["users"] = group.query_id.nunique()
        row.update({metric: float(group[metric].mean()) for metric in metrics})
        rows.append(row)
    return pd.DataFrame(rows)


def exact_seed_signflip(seed_effects: pd.Series) -> tuple[float, float]:
    """Exact two-sided paired randomization test at generator-seed level."""
    values = pd.to_numeric(seed_effects, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(values) or len(values) > 20:
        raise ValueError("Exact sign-flip requires between 1 and 20 seed effects")
    observed = abs(float(values.mean()))
    distribution = []
    for mask in range(1 << len(values)):
        signs = np.array([
            1.0 if mask & (1 << index) else -1.0
            for index in range(len(values))
        ])
        distribution.append(float(np.mean(values * signs)))
    distribution = np.asarray(distribution)
    p_value = float(np.mean(np.abs(distribution) >= observed - 1e-15))
    nonzero = values[values != 0]
    if not len(nonzero):
        consistency = 1.0
    elif np.sign(values.mean()) == 0:
        consistency = float(max(np.mean(nonzero > 0), np.mean(nonzero < 0)))
    else:
        consistency = float(np.mean(np.sign(nonzero) == np.sign(values.mean())))
    return p_value, consistency


def paired_bootstrap(per_user: pd.DataFrame, config: dict) -> pd.DataFrame:
    primary = per_user[per_user.task == config["evaluation"]["task"]].copy()
    # Model stochasticity is averaged inside each release before release/user resampling.
    primary = primary.groupby(
        ["model", "mechanism", "generator_seed", "query_id"], as_index=False
    )[["recall_at_10", "ndcg_at_10"]].mean()
    rng = np.random.default_rng(int(config["evaluation"]["bootstrap_seed"]))
    resamples = int(config["evaluation"]["bootstrap_resamples"])
    rows = []
    for model in sorted(primary.model.unique()):
        model_frame = primary[primary.model == model]
        for mechanism in MECHANISMS[1:]:
            for metric in config["evaluation"]["metrics"]:
                table = model_frame.pivot_table(
                    index=["generator_seed", "query_id"], columns="mechanism",
                    values=metric,
                ).dropna(subset=["control", mechanism])
                table["delta"] = table[mechanism] - table.control
                observed = float(table.delta.mean())
                seeds = sorted(table.index.get_level_values(0).unique())
                users = sorted(table.index.get_level_values(1).unique())
                seed_effects = table.groupby(level=0).delta.mean()
                exact_p, sign_consistency = exact_seed_signflip(seed_effects)
                draws = []
                for _ in range(resamples):
                    sampled_seeds = rng.choice(seeds, len(seeds), replace=True)
                    sampled_users = rng.choice(users, len(users), replace=True)
                    values = []
                    for seed in sampled_seeds:
                        series = table.xs(seed, level=0).delta
                        values.extend(series.reindex(sampled_users).dropna().tolist())
                    draws.append(float(np.mean(values)))
                values = np.asarray(draws)
                p_value = 2 * (min((values <= 0).sum(), (values >= 0).sum()) + 1) / (resamples + 1)
                rows.append({
                    "model": model, "mechanism": mechanism, "metric": metric,
                    "generator_seeds": len(seeds), "users": len(users),
                    "delta_stress_minus_control": observed,
                    "ci95_lower": float(np.quantile(values, .025)),
                    "ci95_upper": float(np.quantile(values, .975)),
                    "bootstrap_p_value": min(1.0, float(p_value)),
                    "exact_seed_signflip_p_value": exact_p,
                    "seed_sign_consistency": sign_consistency,
                })
    result = pd.DataFrame(rows)
    result["fdr_q_value"] = result.groupby("metric").exact_seed_signflip_p_value.transform(
        benjamini_hochberg
    )
    return result


def run(config_path: Path, stage: str, resume: bool) -> None:
    config = load_yaml(config_path)
    seed_stage = "pilot" if stage == "audit" else stage
    seeds = [int(value) for value in config["stages"][f"{seed_stage}_seeds"]]
    output = Path(config["experiment"]["output_dir"]) / stage
    conditions = output / "conditions"
    transformed_dir = output / "transformed"
    conditions.mkdir(parents=True, exist_ok=True)
    transformed_dir.mkdir(parents=True, exist_ok=True)
    protocol, queries, catalog, histories, catalog_histories, real_popularity = context(config)
    bpr_selected = json.loads(Path(config["models"]["bpr_selection"]).read_text(encoding="utf-8"))
    tifu = json.loads(Path(config["models"]["tifu_selection"]).read_text(encoding="utf-8"))["selected"]
    if stage == "audit":
        audits = []
        for seed in seeds:
            original = load_source(config, seed, catalog)
            for mechanism in MECHANISMS:
                print(f"Auditing {mechanism}, seed={seed} ...", flush=True)
                frame = transform(original, mechanism, seed, config)
                audit = audit_transformation(original, frame, mechanism, config)
                audit.update({"generator_seed": seed})
                audits.append(audit)
        audits_frame = pd.DataFrame(audits)
        audits_frame.to_csv(output / "transformation_audits.csv", index=False)
        failures = audits_frame[audits_frame.status != "PASS"]
        manifest = {
            "status": "PASS" if failures.empty else "FAIL",
            "phase": "B2B_MECHANISM_STRESS_AUDIT",
            "analysis_status": "exploratory_post_hoc_validation_only",
            "seeds": seeds, "mechanisms": list(MECHANISMS),
            "test_data_used": False, "final_test_outputs_used": False,
            "config_sha256": file_sha256(config_path),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(manifest, indent=2), flush=True)
        if not failures.empty:
            raise RuntimeError(f"Transformation audit failures: {failures.mechanism.tolist()}")
        return
    all_paths, audits = [], []
    total = len(seeds) * len(MECHANISMS) * 7
    completed = 0
    for seed in seeds:
        original = load_source(config, seed, catalog)
        for mechanism in MECHANISMS:
            cache_dir = transformed_dir / f"seed_{seed:06d}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache = cache_dir / f"{mechanism}.parquet"
            cache_meta = cache.with_suffix(".json")
            cache_identity = {
                "config_sha256": file_sha256(config_path),
                "mechanism_code_sha256": file_sha256(
                    ROOT / "src/synthetic_rec_eval/evaluation/mechanism_stress.py"
                ),
                "seed": seed, "mechanism": mechanism,
            }
            reusable = False
            if resume and cache.exists() and cache_meta.exists():
                reusable = json.loads(cache_meta.read_text(encoding="utf-8")) == cache_identity
            if reusable:
                frame = pd.read_parquet(cache)
                frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
            else:
                frame = transform(original, mechanism, seed, config)
                frame.to_parquet(cache, index=False)
                cache_meta.write_text(json.dumps(cache_identity, indent=2), encoding="utf-8")
            audit = audit_transformation(original, frame, mechanism, config)
            audit.update({"generator_seed": seed})
            audits.append(audit)
            if audit["status"] != "PASS":
                pd.DataFrame(audits).to_csv(output / "transformation_audits.csv", index=False)
                raise RuntimeError(f"Transformation audit failed: {mechanism}, seed={seed}")
            label = f"G3-U2S::{mechanism}"
            fallback = global_popularity_scores(frame)
            for model_name in ("global_popularity", "recency_popularity"):
                meta = {"stage": stage, "seed": seed, "mechanism": mechanism,
                        "model": model_name, "config_sha256": file_sha256(config_path)}
                def build_baseline(model_name=model_name, frame=frame, label=label,
                                   mechanism=mechanism, seed=seed):
                    scores = global_popularity_scores(frame) if model_name == "global_popularity" else recency_popularity_scores(
                        frame, protocol["protocol"]["train_end"],
                        float(config["models"]["recency_popularity"]["half_life_days"]),
                    )
                    result = baseline_evaluation(
                        model_name, scores, label, mechanism, seed, queries,
                        histories, catalog, real_popularity,
                    )
                    result["mechanism"] = mechanism
                    return result[result.task == config["evaluation"]["task"]]
                path = save_condition(conditions, meta, build_baseline, resume)
                all_paths.append(path); completed += 1
                print(f"[{completed}/{total}] {model_name}, {mechanism}, seed={seed}", flush=True)
            meta = {"stage": stage, "seed": seed, "mechanism": mechanism,
                    "model": "basket_item_knn", "config_sha256": file_sha256(config_path)}
            def build_item(frame=frame, label=label, mechanism=mechanism, seed=seed,
                           fallback=fallback):
                pars = config["models"]["basket_item_knn"]
                model = build_basket_item_knn(
                    basket_pair_statistics(frame), int(pars["neighbor_k"]),
                    float(pars["shrinkage"]),
                )
                result, _ = evaluate_item_knn(
                    model, label, mechanism, seed, queries, histories, catalog,
                    fallback, real_popularity, int(pars["query_baskets"]),
                    config["evaluation"]["task"], int(pars["neighbor_k"]),
                    float(pars["shrinkage"]),
                )
                result["model_seed"] = 0; result["mechanism"] = mechanism
                return result
            path = save_condition(conditions, meta, build_item, resume)
            all_paths.append(path); completed += 1
            print(f"[{completed}/{total}] basket_item_knn, {mechanism}, seed={seed}", flush=True)
            meta = {"stage": stage, "seed": seed, "mechanism": mechanism,
                    "model": "tifu_knn", "config_sha256": file_sha256(config_path)}
            def build_tifu(frame=frame, label=label, mechanism=mechanism, seed=seed):
                model = fit_tifu_knn(
                    frame, catalog, int(tifu["group_size"]),
                    float(tifu["within_group_decay"]), float(tifu["across_group_decay"]),
                )
                result = evaluate_tifu(
                    model, label, mechanism, seed, queries, catalog_histories,
                    catalog, real_popularity, tifu,
                    tasks=(config["evaluation"]["task"],),
                )
                result["model"] = "tifu_knn"; result["model_seed"] = 0
                result["mechanism"] = mechanism
                return result
            path = save_condition(conditions, meta, build_tifu, resume)
            all_paths.append(path); completed += 1
            print(f"[{completed}/{total}] tifu_knn, {mechanism}, seed={seed}", flush=True)
            for model_seed in config["stages"]["model_seeds"]:
                model_seed = int(model_seed)
                meta = {"stage": stage, "seed": seed, "mechanism": mechanism,
                        "model": "bpr_mf", "model_seed": model_seed,
                        "config_sha256": file_sha256(config_path)}
                def build_bpr(frame=frame, label=label, mechanism=mechanism,
                              seed=seed, model_seed=model_seed):
                    model, _, _ = train_config(
                        frame, catalog, bpr_selected["bpr"], model_seed,
                        bpr_selected["bpr"]["batch_size"],
                    )
                    result = evaluate_bpr(
                        model, queries, histories, catalog, real_popularity,
                        bpr_selected["fold_in"], label, mechanism, seed, model_seed,
                        tasks=(config["evaluation"]["task"],),
                    )
                    if not result.fold_in_converged.all():
                        raise RuntimeError("Stress-test BPR fold-in did not converge")
                    result["mechanism"] = mechanism
                    return result
                path = save_condition(conditions, meta, build_bpr, resume)
                all_paths.append(path); completed += 1
                print(f"[{completed}/{total}] bpr_mf/{model_seed}, {mechanism}, seed={seed}", flush=True)
    audits_frame = pd.DataFrame(audits)
    audits_frame.to_csv(output / "transformation_audits.csv", index=False)
    per_user = pd.concat([pd.read_parquet(path) for path in all_paths], ignore_index=True)
    per_user.to_parquet(output / "validation_metrics_per_user.parquet", index=False)
    summary = summarize(per_user)
    summary.to_csv(output / "validation_metrics_summary.csv", index=False)
    if stage == "multi_seed":
        inference = paired_bootstrap(per_user, config)
        inference.to_csv(output / "paired_hierarchical_bootstrap.csv", index=False)
    manifest = {
        "status": "PASS", "phase": f"B2B_MECHANISM_STRESS_{stage.upper()}",
        "analysis_status": "exploratory_post_hoc_validation_only",
        "seeds": seeds, "mechanisms": list(MECHANISMS),
        "models": config["models"]["names"], "validation_queries": int(queries.query_id.nunique()),
        "test_data_used": False, "final_test_outputs_used": False,
        "generator_retuning_authorized": False,
        "config_sha256": file_sha256(config_path),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["audit", "pilot", "multi_seed"])
    parser.add_argument("--config", default="configs/experiments/b2b_mechanism_stress.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(Path(args.config), args.stage, args.resume)


if __name__ == "__main__":
    main()
