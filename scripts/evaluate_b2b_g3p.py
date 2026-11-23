from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.evaluation import (
    basket_any_neighbor_hit_rate, basket_exact_copy_rate,
    basket_near_copy_summary, basket_neighbor_hit_rate,
    basket_order_mean_neighbor_hit_rate, b2b_fidelity_metrics,
    neighbor_model_diagnostics, user_item_sets, max_jaccard,
)
from synthetic_rec_eval.evaluation.behavioral_tables import (
    behavioral_metrics_by_cohort, popularity_comparison_metrics,
)
from synthetic_rec_eval.evaluation.phase_c_freeze import mean_ci95
from synthetic_rec_eval.generators import B2BGenerator
from synthetic_rec_eval.generators.common import file_sha256
from synthetic_rec_eval.generators.structure import fit_basket_neighbors


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def duration(seconds: float) -> str:
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def verify_release(config: dict) -> tuple[dict, dict]:
    experiment = config["experiment"]
    manifest_path = ROOT / experiment["phase_d_manifest"]
    audit_path = ROOT / experiment["phase_d_audit"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS" or audit.get("status") != "PASS":
        raise RuntimeError("G3-P requires a frozen Phase-D release with PASS audit")
    if int(audit.get("failures", -1)) != 0:
        raise RuntimeError("Phase-D audit contains failures")
    if manifest["protocol"] != config["protocol"]:
        raise ValueError("G3-P protocol differs from frozen Phase D")
    real = [
        artifact for artifact in manifest["artifacts"]
        if artifact["variant"] == "real_training"
    ]
    if len(real) != 1:
        raise RuntimeError("Exactly one frozen real-training artifact is required")
    path = Path(real[0]["path"])
    if file_sha256(path) != real[0]["file_sha256"]:
        raise RuntimeError("Frozen real-training artifact hash changed")
    return manifest, real[0]


def add_metric(
    rows: list[dict], seed: int, variant: str, category: str,
    metric: str, value: float, reference: float | None = None,
) -> None:
    rows.append({
        "seed": int(seed), "variant": variant, "category": category,
        "metric": metric, "reference": reference,
        "value": float(value),
        "absolute_error": (
            abs(float(value) - float(reference))
            if reference is not None and not pd.isna(reference) else math.nan
        ),
    })


def run_seed(config: dict, seed: int, resume: bool) -> Path:
    started = time.perf_counter()
    manifest, real_artifact = verify_release(config)
    real_path = Path(real_artifact["path"])
    print("Loading frozen real training ...", flush=True)
    real = pd.read_parquet(real_path)
    train_end = pd.to_datetime(config["protocol"]["train_end"], utc=True)
    if pd.to_datetime(real.timestamp, utc=True).max() > train_end:
        raise RuntimeError("Frozen real training exceeds G3-P cutoff")

    parameters = config["generator"]
    neighbor_model = fit_basket_neighbors(
        real, min_user_support=int(parameters["basket_neighbor_min_user_support"])
    )
    reference_model = fit_basket_neighbors(real)
    real_fidelity = b2b_fidelity_metrics(real, train_end)
    real_behavior, real_popularity = behavioral_metrics_by_cohort(
        real, train_end, set(real.item_id.astype(str))
    )
    real_item_support = real.drop_duplicates(
        ["order_id", "item_id"]
    ).item_id.astype(str).value_counts()
    real_sets = user_item_sets(real)

    output = ROOT / config["experiment"]["output_dir"] / f"seed_{seed:06d}"
    output.mkdir(parents=True, exist_ok=True)
    variants = [
        ("G3-U2S", float(parameters["baseline_marginal_popularity_strength"])),
        ("G3-P", float(parameters["candidate_marginal_popularity_strength"])),
    ]
    rows: list[dict] = []
    for index, (label, strength) in enumerate(variants, start=1):
        variant_started = time.perf_counter()
        print(
            f"Variant {index}/{len(variants)}: {label}, seed={seed}, "
            f"marginal_strength={strength}", flush=True,
        )
        file_stem = label.lower().replace("-", "_")
        parquet_path = output / f"{file_stem}.parquet"
        metadata_path = output / f"{file_stem}_metadata.json"
        if resume and parquet_path.exists() and metadata_path.exists():
            saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            saved_strength = float(
                saved_metadata["marginal_popularity_calibration"]["strength"]
            )
            if saved_strength != strength or int(saved_metadata["seed"]) != int(seed):
                raise RuntimeError(
                    f"Cannot resume {label}: saved metadata do not match this pilot"
                )
            synthetic = pd.read_parquet(parquet_path)
            print(f"  reusing {parquet_path}", flush=True)
        else:
            generator = B2BGenerator(
                strategy="structure_aware", seed=int(seed),
                repeat_prior_strength=float(parameters["repeat_prior_strength"]),
                cooccurrence_strength=float(parameters["cooccurrence_strength"]),
                basket_coherence_strength=float(parameters["basket_coherence_strength"]),
                repeat_structure_candidate_dates=int(
                    parameters["repeat_structure_candidate_dates"]
                ),
                basket_neighbor_min_user_support=int(
                    parameters["basket_neighbor_min_user_support"]
                ),
                short_history_pooling_strength=float(
                    parameters["short_history_pooling_strength"]
                ),
                short_history_max_orders=int(parameters["short_history_max_orders"]),
                marginal_popularity_strength=strength,
                precomputed_basket_neighbors=neighbor_model,
            )
            result = generator.fit(real, train_end).generate()
            synthetic = result.events
            synthetic.to_parquet(parquet_path, index=False)
            metadata_path.write_text(
                json.dumps(result.metadata, indent=2), encoding="utf-8"
            )

        fidelity = b2b_fidelity_metrics(synthetic, train_end)
        for metric in [
            "items", "aggregate_repeat_rate", "mean_user_repeat_rate",
            "std_user_repeat_rate", "median_repeat_interval_days",
            "repeat_interval_q75_days", "repeat_interval_q90_days",
        ]:
            add_metric(
                rows, seed, label, "phase_a", metric,
                fidelity[metric], real_fidelity[metric],
            )

        relation_functions = {
            "basket_neighbor_hit_rate": basket_neighbor_hit_rate,
            "basket_order_mean_neighbor_hit_rate": basket_order_mean_neighbor_hit_rate,
            "basket_any_neighbor_hit_rate": basket_any_neighbor_hit_rate,
        }
        for metric, function in relation_functions.items():
            add_metric(
                rows, seed, label, "phase_b", metric,
                function(synthetic, reference_model), function(real, reference_model),
            )
        candidate_model = fit_basket_neighbors(synthetic)
        for metric, value in neighbor_model_diagnostics(
            reference_model, candidate_model, real_item_support
        ).items():
            add_metric(rows, seed, label, "phase_b", metric, value, 1.0)

        behavior, popularity = behavioral_metrics_by_cohort(
            synthetic, train_end, set(real.item_id.astype(str))
        )
        for metric in ["item_popularity_gini", "top_10pct_interaction_share"]:
            real_value = float(real_behavior[
                (real_behavior.cohort == "all_users")
                & (real_behavior.metric == metric)
            ].iloc[0].value)
            value = float(behavior[
                (behavior.cohort == "all_users") & (behavior.metric == metric)
            ].iloc[0].value)
            add_metric(rows, seed, label, "popularity", metric, value, real_value)
        identity = popularity_comparison_metrics(
            real_popularity, popularity,
            tuple(config["popularity_identity"]["top_fractions"]),
            tuple(config["popularity_identity"]["real_frequency_thresholds"]),
        )
        identity = identity[identity.cohort == "all_users"]
        targets = popularity_comparison_metrics(
            real_popularity, real_popularity,
            tuple(config["popularity_identity"]["top_fractions"]),
            tuple(config["popularity_identity"]["real_frequency_thresholds"]),
        )
        targets = targets[targets.cohort == "all_users"].set_index("metric")
        for row in identity.itertuples(index=False):
            add_metric(
                rows, seed, label, "popularity_identity", row.metric, row.value,
                float(targets.loc[row.metric, "value"]),
            )

        add_metric(
            rows, seed, label, "privacy_descriptive", "basket_exact_copy_rate",
            basket_exact_copy_rate(real, synthetic),
        )
        for metric, value in basket_near_copy_summary(real, synthetic).items():
            add_metric(rows, seed, label, "privacy_descriptive", metric, value)
        trajectory = max_jaccard(user_item_sets(synthetic), real_sets)
        add_metric(
            rows, seed, label, "privacy_descriptive",
            "trajectory_max_jaccard_q95", trajectory.quantile(0.95),
        )
        print(
            f"  completed {label} in {duration(time.perf_counter() - variant_started)}",
            flush=True,
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "g3p_metrics.csv", index=False)
    wide = metrics.pivot(
        index=["seed", "category", "metric"],
        columns="variant", values="value",
    ).reset_index()
    references = metrics.groupby(
        ["seed", "category", "metric"], as_index=False, dropna=False
    ).reference.first()
    wide = wide.merge(
        references, on=["seed", "category", "metric"],
        how="left", validate="one_to_one",
    )
    wide["g3p_minus_g3_u2s"] = wide["G3-P"] - wide["G3-U2S"]
    wide.to_csv(output / "g3p_paired_comparison.csv", index=False)
    (output / "manifest.json").write_text(json.dumps({
        "analysis": config["experiment"]["name"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed), "protocol": config["protocol"],
        "generator": parameters,
        "phase_d_manifest_sha256": file_sha256(
            ROOT / config["experiment"]["phase_d_manifest"]
        ),
        "test_used": False,
        "candidate_status": "EXPERIMENTAL_NOT_RELEASED",
    }, indent=2), encoding="utf-8")
    print(f"G3-P pilot completed in {duration(time.perf_counter() - started)}: {output}")
    return output


def aggregate_confirmatory(config: dict, seeds: list[int]) -> Path:
    root = ROOT / config["experiment"]["confirmatory_output_dir"]
    frames = [
        pd.read_csv(root / f"seed_{seed:06d}" / "g3p_metrics.csv")
        for seed in seeds
    ]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(root / "g3p_confirmatory_all_seeds.csv", index=False)
    summary = combined.groupby(
        ["variant", "category", "metric"], as_index=False, dropna=False
    ).agg(
        n_seeds=("seed", "nunique"), reference=("reference", "first"),
        value_mean=("value", "mean"), value_std=("value", "std"),
        absolute_error_mean=("absolute_error", "mean"),
    )
    summary.to_csv(root / "g3p_confirmatory_summary.csv", index=False)

    wide_value = combined.pivot(
        index=["seed", "category", "metric"], columns="variant", values="value"
    )
    wide_error = combined.pivot(
        index=["seed", "category", "metric"], columns="variant",
        values="absolute_error",
    )
    paired_rows = []
    for key, values in wide_value.groupby(level=["category", "metric"]):
        category, metric = key
        values = values.droplevel(["category", "metric"])
        errors = wide_error.xs((category, metric), level=["category", "metric"])
        delta = values["G3-P"] - values["G3-U2S"]
        delta_mean, delta_half_width = mean_ci95(delta)
        error_delta = errors["G3-P"] - errors["G3-U2S"]
        error_mean, error_half_width = mean_ci95(error_delta)
        paired_rows.append({
            "category": category, "metric": metric,
            "n_pairs": int(delta.notna().sum()),
            "g3_u2s_mean": float(values["G3-U2S"].mean()),
            "g3p_mean": float(values["G3-P"].mean()),
            "g3p_minus_g3_u2s": delta_mean,
            "value_delta_ci95_half_width": delta_half_width,
            "value_delta_ci95_lower": delta_mean - delta_half_width,
            "value_delta_ci95_upper": delta_mean + delta_half_width,
            "absolute_error_increase": error_mean,
            "absolute_error_increase_ci95_half_width": error_half_width,
            "absolute_error_increase_ci95_upper": error_mean + error_half_width,
        })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(root / "g3p_confirmatory_paired_summary.csv", index=False)

    gates = config["confirmatory_gates"]
    decisions = []

    def paired_metric(category: str, metric: str) -> pd.Series:
        selected = paired[(paired.category == category) & (paired.metric == metric)]
        if len(selected) != 1:
            raise RuntimeError(f"Missing confirmatory metric: {category}/{metric}")
        return selected.iloc[0]

    for metric, tolerance in gates["phase_a_max_increase_in_absolute_error"].items():
        row = paired_metric("phase_a", metric)
        upper = float(row.absolute_error_increase_ci95_upper)
        decisions.append({
            "dimension": "phase_a", "metric": metric,
            "decision_quantity": float(row.absolute_error_increase),
            "ci95_half_width": float(row.absolute_error_increase_ci95_half_width),
            "conservative_bound": upper, "threshold": float(tolerance),
            "rule": "upper_CI_of_candidate_minus_baseline_absolute_error <= threshold",
            "status": "PASS" if upper <= float(tolerance) else "FAIL",
        })
    for metric, tolerance in gates["phase_b_max_decrease"].items():
        row = paired_metric("phase_b", metric)
        decrease = -float(row.g3p_minus_g3_u2s)
        half_width = float(row.value_delta_ci95_half_width)
        upper = decrease + half_width
        decisions.append({
            "dimension": "phase_b", "metric": metric,
            "decision_quantity": decrease, "ci95_half_width": half_width,
            "conservative_bound": upper, "threshold": float(tolerance),
            "rule": "upper_CI_of_baseline_minus_candidate <= threshold",
            "status": "PASS" if upper <= float(tolerance) else "FAIL",
        })
    for metric, minimum in gates["popularity_minimum_mean_improvement"].items():
        row = paired_metric(
            "popularity_identity" if metric not in {
                "item_popularity_js_divergence"
            } else "popularity_identity",
            metric,
        )
        direction = -1.0 if metric == "item_popularity_js_divergence" else 1.0
        improvement = direction * float(row.g3p_minus_g3_u2s)
        lower = improvement - float(row.value_delta_ci95_half_width)
        status = "PASS" if improvement >= float(minimum) and lower > 0 else "FAIL"
        decisions.append({
            "dimension": "popularity", "metric": metric,
            "decision_quantity": improvement,
            "ci95_half_width": float(row.value_delta_ci95_half_width),
            "conservative_bound": lower, "threshold": float(minimum),
            "rule": "mean_improvement >= threshold and lower_CI > 0",
            "status": status,
        })
    decision_table = pd.DataFrame(decisions)
    decision_table.to_csv(root / "g3p_confirmatory_decisions.csv", index=False)
    overall = "PASS" if decision_table.status.eq("PASS").all() else "FAIL"
    (root / "g3p_confirmatory_decision.json").write_text(json.dumps({
        "status": overall, "seeds": seeds,
        "candidate": "G3-P", "baseline": "G3-U2S",
        "marginal_popularity_strength": config["generator"][
            "candidate_marginal_popularity_strength"
        ],
        "test_used": False,
        "privacy_membership_required_before_release": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"Confirmatory G3-P decision: {overall} ({root})", flush=True)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate experimental G3-P")
    parser.add_argument(
        "--config", type=Path,
        default=Path("configs/experiments/b2b_g3p_pilot.yaml"),
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--confirmatory", action="store_true",
        help="Run the ten predeclared confirmatory seeds and aggregate paired gates",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.confirmatory:
        if args.seed is not None:
            raise ValueError("--seed cannot be combined with --confirmatory")
        seeds = list(map(int, config["experiment"]["confirmatory_seeds"]))
        original_output = config["experiment"]["output_dir"]
        config["experiment"]["output_dir"] = config["experiment"][
            "confirmatory_output_dir"
        ]
        try:
            for index, seed in enumerate(seeds, start=1):
                print(f"\nConfirmatory seed {index}/{len(seeds)}: {seed}", flush=True)
                run_seed(config, seed, args.resume)
            aggregate_confirmatory(config, seeds)
        finally:
            config["experiment"]["output_dir"] = original_output
    else:
        seed = args.seed or int(config["experiment"]["pilot_seed"])
        run_seed(config, seed, args.resume)


if __name__ == "__main__":
    main()
