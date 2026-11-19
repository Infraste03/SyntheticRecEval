from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation import (
    basket_any_neighbor_hit_rate, basket_exact_copy_rate,
    basket_exact_copy_rate_by_size, basket_near_copy_summary,
    basket_neighbor_hit_rate, basket_neighbor_hit_rate_by_size,
    basket_order_mean_neighbor_hit_rate, b2b_fidelity_metrics,
    b2b_user_profiles, max_jaccard, neighbor_model_diagnostics,
    standardized_nearest_distances, user_item_sets,
)
from synthetic_rec_eval.generators import B2BGenerator
from synthetic_rec_eval.generators.structure import fit_basket_neighbors


def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _row(
    support: int, category: str, metric: str, value, reference=None,
    variant: str | None = None, pooling_strength: float = 0.0,
) -> dict:
    return {
        "min_user_support": int(support),
        "variant": variant or f"G3-U{support}",
        "short_history_pooling_strength": float(pooling_strength),
        "category": category, "metric": metric,
        "value": float(value),
        "reference": float(reference) if reference is not None else float("nan"),
        "absolute_error": (
            abs(float(value) - float(reference)) if reference is not None else float("nan")
        ),
    }


def run(
    config_path: str, seed: int, supports: list[int], output_dir: str,
    u2s_pooling_strength: float | None = None,
    short_history_max_orders: int = 5,
    resume: bool = False,
) -> None:
    started = time.perf_counter()
    config = _load_yaml(config_path)
    dataset_config = _load_yaml(config["experiment"]["dataset_config"])
    train_end = pd.to_datetime(config["protocol"]["train_end"], utc=True)
    print("Loading B2B training data ...", flush=True)
    events, _ = load_b2b(dataset_config)
    training = events[pd.to_datetime(events.timestamp, utc=True) <= train_end].copy()
    training_pairs = training.drop_duplicates(["order_id", "item_id"])
    real_metrics = b2b_fidelity_metrics(training, train_end)
    reference_model = fit_basket_neighbors(training)
    item_support = training_pairs.item_id.astype(str).value_counts()
    real_profiles = b2b_user_profiles(training, train_end)
    real_loo_distance = standardized_nearest_distances(
        real_profiles, real_profiles, exclude_same_ids=True
    )
    real_sets = user_item_sets(training)

    output = Path(output_dir) / f"seed_{seed:06d}"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    variants = [(f"G3-U{support}", int(support), 0.0) for support in supports]
    if u2s_pooling_strength is not None:
        variants.append(("G3-U2S", 2, float(u2s_pooling_strength)))
    for index, (variant, support, pooling_strength) in enumerate(variants, start=1):
        variant_started = time.perf_counter()
        print(
            f"Variant {index}/{len(variants)}: {variant} "
            f"(minimum {support} distinct user(s) per edge) ...",
            flush=True,
        )
        filtered_model = fit_basket_neighbors(
            training, min_user_support=int(support)
        )
        generator = B2BGenerator(
            strategy="structure_aware", seed=int(seed),
            repeat_prior_strength=config["generator"].get("repeat_prior_strength", 5.0),
            cooccurrence_strength=config["generator"].get("cooccurrence_strength", 0.7),
            basket_coherence_strength=config["generator"].get(
                "basket_coherence_strength", 1.5
            ),
            repeat_structure_candidate_dates=config["generator"].get(
                "repeat_structure_candidate_dates", 12
            ),
            basket_neighbor_min_user_support=int(support),
            short_history_pooling_strength=pooling_strength,
            short_history_max_orders=int(short_history_max_orders),
            precomputed_basket_neighbors=filtered_model,
        )
        file_stem = variant.lower().replace("-", "_")
        parquet_path = output / f"{file_stem}.parquet"
        result = None
        if resume and parquet_path.exists():
            print(f"  reusing completed release: {parquet_path}", flush=True)
            synthetic = pd.read_parquet(parquet_path)
        else:
            result = generator.fit(training, train_end).generate()
            synthetic = result.events
            synthetic.to_parquet(parquet_path, index=False)

        def row(category: str, metric: str, value, reference=None) -> dict:
            return _row(
                support, category, metric, value, reference,
                variant=variant, pooling_strength=pooling_strength,
            )

        rows.append(row("model", "retained_focal_items", len(filtered_model)))
        rows.append(row(
            "model", "retained_directed_edges",
            sum(len(values) for values, _weights in filtered_model.values()),
        ))
        synthetic_metrics = b2b_fidelity_metrics(synthetic, train_end)
        fidelity_metrics = [
            "items", "aggregate_repeat_rate", "mean_user_repeat_rate",
            "std_user_repeat_rate", "median_repeat_interval_days",
            "repeat_interval_q75_days", "repeat_interval_q90_days",
        ]
        for metric in fidelity_metrics:
            rows.append(row(
                "fidelity", metric, synthetic_metrics[metric], real_metrics[metric]
            ))

        relation_functions = {
            "basket_neighbor_hit_rate": basket_neighbor_hit_rate,
            "basket_order_mean_neighbor_hit_rate": basket_order_mean_neighbor_hit_rate,
            "basket_any_neighbor_hit_rate": basket_any_neighbor_hit_rate,
        }
        for metric, function in relation_functions.items():
            rows.append(row(
                "structure", metric,
                function(synthetic, reference_model), function(training, reference_model),
            ))
        real_by_size = basket_neighbor_hit_rate_by_size(training, reference_model)
        synthetic_by_size = basket_neighbor_hit_rate_by_size(synthetic, reference_model)
        for label, value in synthetic_by_size.items():
            rows.append(row(
                "structure", f"basket_neighbor_hit_rate_{label}",
                value, real_by_size[label],
            ))
        candidate_model = fit_basket_neighbors(synthetic)
        for metric, value in neighbor_model_diagnostics(
            reference_model, candidate_model, item_support
        ).items():
            rows.append(row("structure", metric, value, 1.0))

        rows.append(row(
            "privacy", "basket_exact_copy_rate",
            basket_exact_copy_rate(training, synthetic),
        ))
        for label, value in basket_exact_copy_rate_by_size(training, synthetic).items():
            rows.append(row("privacy", f"basket_exact_copy_rate_{label}", value))
        for metric, value in basket_near_copy_summary(training, synthetic).items():
            rows.append(row("privacy", metric, value))
        trajectory = max_jaccard(user_item_sets(synthetic), real_sets)
        rows.extend([
            row("privacy", "trajectory_max_jaccard_median", trajectory.median()),
            row("privacy", "trajectory_max_jaccard_q95", trajectory.quantile(0.95)),
            row("privacy", "trajectory_max_jaccard_max", trajectory.max()),
            row("privacy", "trajectory_fraction_ge_0_50", (trajectory >= 0.50).mean()),
        ])
        synthetic_profiles = b2b_user_profiles(synthetic, train_end)
        behavior_distance = standardized_nearest_distances(
            synthetic_profiles, real_profiles
        )
        rows.append(row(
            "privacy", "behavior_distance_ratio_to_real_leave_one_out",
            behavior_distance.median() / real_loo_distance.median(),
        ))
        if result is not None:
            (output / f"{file_stem}_metadata.json").write_text(
                json.dumps(result.metadata, indent=2), encoding="utf-8"
            )
        print(
            f"  completed {variant} in "
            f"{_duration(time.perf_counter() - variant_started)}",
            flush=True,
        )

    metrics = pd.DataFrame(rows)
    metrics.insert(0, "seed", int(seed))
    metrics.to_csv(output / "privacy_utility_metrics.csv", index=False)
    (output / "manifest.json").write_text(json.dumps({
        "config": config_path, "seed": int(seed),
        "min_user_support_values": list(map(int, supports)),
        "u2s_pooling_strength": u2s_pooling_strength,
        "short_history_max_orders": int(short_history_max_orders),
        "training_users": int(training.user_id.nunique()),
        "training_orders": int(training.order_id.nunique()),
        "test_window_used": False,
        "privacy_claim": "empirical_sensitivity_analysis_no_formal_guarantee",
    }, indent=2), encoding="utf-8")
    print(
        f"Sensitivity pilot completed in {_duration(time.perf_counter() - started)}: "
        f"{output}", flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="B2B G3 cross-user support privacy-utility sensitivity"
    )
    parser.add_argument("--config", default="configs/experiments/b2b_generators.yaml")
    parser.add_argument("--seed", type=int, default=1501)
    parser.add_argument(
        "--seeds", nargs="+", type=int,
        help="Run multiple paired confirmatory seeds instead of --seed",
    )
    parser.add_argument("--supports", nargs="+", type=int, default=[1, 2, 3, 5])
    parser.add_argument("--u2s-pooling-strength", type=float)
    parser.add_argument("--short-history-max-orders", type=int, default=5)
    parser.add_argument(
        "--resume", action="store_true",
        help="Reuse variant Parquet files already completed in the seed directory",
    )
    parser.add_argument(
        "--output-dir", default="results/privacy_utility_sensitivity/b2b"
    )
    args = parser.parse_args()
    if any(value < 1 for value in args.supports):
        raise ValueError("All --supports values must be positive")
    if len(set(args.supports)) != len(args.supports):
        raise ValueError("--supports values must be unique")
    if args.u2s_pooling_strength is not None and args.u2s_pooling_strength <= 0:
        raise ValueError("--u2s-pooling-strength must be positive")
    if args.short_history_max_orders < 1:
        raise ValueError("--short-history-max-orders must be positive")
    seeds = args.seeds if args.seeds is not None else [args.seed]
    for seed_index, seed in enumerate(seeds, start=1):
        print(f"\nConfirmatory seed {seed_index}/{len(seeds)}: {seed}", flush=True)
        run(
            args.config, seed, args.supports, args.output_dir,
            args.u2s_pooling_strength, args.short_history_max_orders, args.resume,
        )
    frames = [
        pd.read_csv(
            Path(args.output_dir) / f"seed_{seed:06d}" / "privacy_utility_metrics.csv"
        )
        for seed in seeds
    ]
    combined = pd.concat(frames, ignore_index=True)
    root = Path(args.output_dir)
    combined.to_csv(root / "confirmatory_all_seeds.csv", index=False)
    summary = combined.groupby(
        ["min_user_support", "variant", "category", "metric"], as_index=False
    ).agg(
        n_seeds=("seed", "nunique"), reference=("reference", "first"),
        value_mean=("value", "mean"), value_std=("value", "std"),
        value_min=("value", "min"), value_max=("value", "max"),
        absolute_error_mean=("absolute_error", "mean"),
    )
    summary.to_csv(root / "confirmatory_summary.csv", index=False)
    if 1 in args.supports:
        baseline = combined[combined.min_user_support == 1][
            ["seed", "category", "metric", "value"]
        ].rename(columns={"value": "u1_value"})
        paired = combined.merge(
            baseline, on=["seed", "category", "metric"], how="left",
            validate="many_to_one",
        )
        paired["delta_vs_u1"] = paired.value - paired.u1_value
        paired.to_csv(root / "confirmatory_paired_differences.csv", index=False)
    print(f"Aggregated confirmatory results: {root / 'confirmatory_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
