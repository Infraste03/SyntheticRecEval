from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "results" / ".matplotlib"),
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from synthetic_rec_eval.evaluation.fidelity import (
    b2b_fidelity_metrics, compare_fidelity, item_popularity_js,
)
from synthetic_rec_eval.evaluation.fidelity_utility_alignment import (
    alignment_statistics, benjamini_hochberg, family_scores,
)
from synthetic_rec_eval.evaluation.relational import (
    basket_any_neighbor_hit_rate, basket_neighbor_hit_rate,
    basket_order_mean_neighbor_hit_rate, neighbor_model_diagnostics,
)
from synthetic_rec_eval.generators.structure import fit_basket_neighbors


ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def portable_artifact_path(release_dir: Path, manifest_path: str) -> Path:
    original = Path(manifest_path.replace("\\", "/"))
    if original.name == "real_training_analytical.parquet":
        return release_dir / original.name
    parent = original.parent.name
    return release_dir / parent / original.name


def b2b_fidelity(release_dir: Path, train_end: str) -> pd.DataFrame:
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS":
        raise RuntimeError("B2B Phase-D release is not PASS")
    artifacts = manifest["artifacts"]
    real_entry = next(row for row in artifacts if row["label"] == "Real")
    real_path = portable_artifact_path(release_dir, real_entry["path"])
    if sha256(real_path) != real_entry["file_sha256"]:
        raise RuntimeError(f"Changed B2B release artifact: {real_path}")
    real = pd.read_parquet(real_path)
    real_metrics = b2b_fidelity_metrics(real, train_end)
    reference_neighbors = fit_basket_neighbors(real)
    item_support = real.item_id.astype(str).value_counts()
    real_relational = {
        "basket_neighbor_hit_error": basket_neighbor_hit_rate(real, reference_neighbors),
        "basket_order_neighbor_hit_error": basket_order_mean_neighbor_hit_rate(real, reference_neighbors),
        "basket_any_neighbor_hit_error": basket_any_neighbor_hit_rate(real, reference_neighbors),
    }
    rows = []
    synthetic_entries = [entry for entry in artifacts if entry["label"] != "Real"]
    for index, entry in enumerate(synthetic_entries, start=1):
        print(
            f"B2B fidelity {index}/{len(synthetic_entries)}: "
            f"{entry['label']}, seed={entry['seed']}",
            flush=True,
        )
        path = portable_artifact_path(release_dir, entry["path"])
        if sha256(path) != entry["file_sha256"]:
            raise RuntimeError(f"Changed B2B release artifact: {path}")
        synthetic = pd.read_parquet(path)
        generated = b2b_fidelity_metrics(synthetic, train_end)
        comparison = compare_fidelity(real_metrics, {entry["label"]: generated})
        comparison["domain"] = "b2b"
        comparison["source"] = entry["label"]
        comparison["generator_seed"] = int(entry["seed"])
        rows.append(comparison)
        extra = [{
            "metric": "item_popularity_js", "generator": entry["label"],
            "real": 1.0,
            "synthetic": 1.0 - item_popularity_js(real, synthetic),
        }]
        candidate_neighbors = fit_basket_neighbors(synthetic)
        diagnostics = neighbor_model_diagnostics(
            reference_neighbors, candidate_neighbors, item_support
        )
        observed = {
            "basket_neighbor_hit_error": basket_neighbor_hit_rate(synthetic, reference_neighbors),
            "basket_order_neighbor_hit_error": basket_order_mean_neighbor_hit_rate(synthetic, reference_neighbors),
            "basket_any_neighbor_hit_error": basket_any_neighbor_hit_rate(synthetic, reference_neighbors),
        }
        for metric, value in observed.items():
            extra.append({"metric": metric, "generator": entry["label"],
                          "real": real_relational[metric], "synthetic": value})
        extra.extend([
            {"metric": "neighbor_topk_error", "generator": entry["label"],
             "real": 1.0, "synthetic": diagnostics.get("topk_macro_recall", np.nan)},
            {"metric": "neighbor_weighted_edge_mass_error", "generator": entry["label"],
             "real": 1.0, "synthetic": diagnostics.get(
                 "edge_mass_frequency_weighted_recall", np.nan)},
        ])
        extra_frame = pd.DataFrame(extra)
        extra_frame["absolute_error"] = (extra_frame.synthetic - extra_frame.real).abs()
        extra_frame["relative_error"] = extra_frame.absolute_error / extra_frame.real.abs()
        extra_frame["domain"] = "b2b"
        extra_frame["source"] = entry["label"]
        extra_frame["generator_seed"] = int(entry["seed"])
        rows.append(extra_frame)
    return pd.concat(rows, ignore_index=True)


def b2c_fidelity(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    mapping = {"aggregate": "G1", "behavior_aware": "G2"}
    frame = frame[frame.generator.isin(mapping)].copy()
    frame["domain"] = "prime_pantry"
    frame["source"] = frame.generator.map(mapping)
    frame["generator_seed"] = frame.seed.astype(int)
    return frame


def utility_from_per_user_frame(frame: pd.DataFrame) -> pd.DataFrame:
    # This is a per-user table: ``cohort`` stores each user's stratum rather
    # than an additional pre-aggregated ``all`` row. Pool users only after
    # selecting the task, otherwise every B2B observation would be removed.
    frame = frame[frame.task == "repeat_allowed"]
    frame = frame[frame.model.isin([
        "global_popularity", "recency_popularity", "basket_item_knn",
        "bpr_mf", "tifu_knn",
    ])]
    long = frame.melt(
        id_vars=["model", "source", "generator_seed", "model_seed"],
        value_vars=["recall_at_10", "ndcg_at_10"],
        var_name="utility_metric", value_name="utility",
    )
    condition = long.groupby(
        ["model", "source", "generator_seed", "model_seed", "utility_metric"],
        dropna=False, as_index=False,
    ).utility.mean()
    return utility_gaps(condition, "b2b")


def utility_from_per_user(path: Path) -> pd.DataFrame:
    return utility_from_per_user_frame(pd.read_parquet(path))


def utility_from_conditions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame.task == "repeat_allowed"].copy()
    frame["source"] = frame.source.map({
        "real_training": "Real", "G1_aggregate": "G1",
        "G2_behavior_aware": "G2",
    })
    long = frame.melt(
        id_vars=["model", "source", "generator_seed", "model_seed"],
        value_vars=["recall_at_10", "ndcg_at_10"],
        var_name="utility_metric", value_name="utility",
    )
    return utility_gaps(long, "prime_pantry")


def utility_gaps(frame: pd.DataFrame, domain: str) -> pd.DataFrame:
    # Average stochastic model seeds first: generator seed remains the
    # independent release-level unit used in the alignment analysis.
    averaged = frame.groupby(
        ["model", "source", "generator_seed", "utility_metric"],
        dropna=False, as_index=False,
    ).utility.mean()
    real = averaged[averaged.source == "Real"].groupby(
        ["model", "utility_metric"], as_index=False
    ).utility.mean().rename(columns={"utility": "real_utility"})
    synthetic = averaged[averaged.source != "Real"].merge(
        real, on=["model", "utility_metric"], validate="many_to_one"
    )
    synthetic["utility_gap"] = (synthetic.utility - synthetic.real_utility).abs()
    synthetic["domain"] = domain
    synthetic["generator_seed"] = synthetic.generator_seed.astype(int)
    return synthetic


def plot_heatmap(results: pd.DataFrame, domain: str, output: Path) -> None:
    selected = results[results.domain == domain]
    matrix = selected.pivot_table(
        index="fidelity_family", columns=["model", "utility_metric"],
        values="stratified_rank_correlation",
    )
    fig, axis = plt.subplots(figsize=(max(9, matrix.shape[1] * 1.15),
                                      max(3.5, matrix.shape[0] * .7)))
    image = axis.imshow(matrix.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    labels = [f"{model}\n{metric.replace('_at_10', '@10')}" for model, metric in matrix.columns]
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iloc[row, column]
            if pd.notna(value):
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8)
    axis.set_title(f"Fidelity–utility alignment ({domain}; within-generator ranks)")
    fig.colorbar(image, ax=axis, label="rank correlation")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(config_path: Path, reuse_derived_fidelity: bool = False) -> None:
    config = load_yaml(config_path)
    settings = config["analysis"]
    output = ROOT / settings["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    cache_path = output / "fidelity_metrics_aligned.csv"
    if reuse_derived_fidelity and cache_path.exists():
        print("Reusing previously derived fidelity metrics ...", flush=True)
        cached = pd.read_csv(cache_path)
        expected = {"b2b": 30, "prime_pantry": 20}
        observed = {
            domain: len(group[["source", "generator_seed"]].drop_duplicates())
            for domain, group in cached.groupby("domain")
        }
        if observed != expected:
            raise RuntimeError(
                f"Invalid derived-fidelity cache: expected {expected}, observed {observed}"
            )
        b2b = cached[cached.domain == "b2b"].copy()
        b2c = cached[cached.domain == "prime_pantry"].copy()
    else:
        print("Verifying and reading frozen B2B artifacts ...", flush=True)
        b2b = b2b_fidelity(
            ROOT / "results/releases/b2b/phase_d_v1", "2027-12-20T23:59:59Z"
        )
        print("Reading frozen Prime Pantry fidelity artifacts ...", flush=True)
        b2c = b2c_fidelity(
            ROOT / "results/synthetic/prime_pantry/fidelity_all_seeds.csv"
        )
    fidelity = pd.concat([b2b, b2c], ignore_index=True)
    scores = pd.concat([
        family_scores(b2b, config["families"]["b2b"]),
        family_scores(b2c, config["families"]["prime_pantry"]),
    ], ignore_index=True)
    utility = pd.concat([
        utility_from_per_user(
            ROOT / "results/recommenders/b2b/v1/final_test/final_metrics_per_user.parquet"
        ),
        utility_from_conditions(
            ROOT / "results/recommenders/prime_pantry/v1/final_test/condition_metrics.csv"
        ),
    ], ignore_index=True)
    joined = scores.merge(
        utility, on=["domain", "source", "generator_seed"], validate="many_to_many"
    )
    print("Estimating stratified correlations, bootstrap CIs and permutation tests ...",
          flush=True)
    rows = []
    for keys, group in joined.groupby(
        ["domain", "model", "utility_metric", "fidelity_family"], sort=True
    ):
        result = alignment_statistics(
            group, resamples=int(settings["bootstrap_resamples"]),
            permutations=int(settings["permutation_resamples"]),
            seed=int(settings["random_seed"]) + len(rows),
        )
        rows.append(dict(zip(
            ["domain", "model", "utility_metric", "fidelity_family"], keys
        )) | result)
    results = pd.DataFrame(rows)
    results["fdr_q_value"] = results.groupby(
        ["domain", "utility_metric"]
    ).permutation_p_value.transform(benjamini_hochberg)
    fidelity.to_csv(output / "fidelity_metrics_aligned.csv", index=False)
    scores.to_csv(output / "fidelity_family_scores.csv", index=False)
    utility.to_csv(output / "utility_gaps.csv", index=False)
    joined.to_csv(output / "alignment_observations.csv", index=False)
    results.to_csv(output / "alignment_results.csv", index=False)
    for domain in results.domain.unique():
        plot_heatmap(results, domain, output / f"alignment_heatmap_{domain}.png")
    manifest = {
        "status": "PASS", "analysis": settings["name"],
        "analysis_status": settings["status"],
        "causal_claim": False, "generators_modified": False,
        "test_recomputed": False, "frozen_artifacts_only": True,
        "domains": sorted(results.domain.unique()),
        "observations": int(len(joined)), "comparisons": int(len(results)),
        "config_sha256": sha256(config_path),
        "interpretation": (
            "Positive correlations mean that larger within-generator fidelity "
            "error is associated with a larger absolute downstream utility gap."
        ),
    }
    (output / "alignment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/experiments/fidelity_utility_alignment.yaml")
    parser.add_argument(
        "--reuse-derived-fidelity", action="store_true",
        help="Reuse a complete derived fidelity table after validating its seed coverage",
    )
    args = parser.parse_args()
    run(args.config.resolve(), args.reuse_derived_fidelity)


if __name__ == "__main__":
    main()
