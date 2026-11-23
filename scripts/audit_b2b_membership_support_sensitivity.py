from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation import (
    b2b_user_profiles, max_jaccard, max_weighted_jaccard, roc_auc,
    standardized_nearest_distance_ratios, standardized_nearest_distances,
    user_item_sets,
)
from synthetic_rec_eval.generators import B2BGenerator
from synthetic_rec_eval.generators.structure import fit_basket_neighbors


def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _fold(value: str, folds: int, repeat: int) -> int:
    token = f"membership-repeat-{repeat}|{value}"
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % folds


def _activity_label(orders: float) -> str:
    return "orders_1_5" if orders <= 5 else "orders_6_20" if orders <= 20 else "orders_21_plus"


def run(
    config_path: str, folds: int, repeats: int, seed: int,
    supports: list[int], output_dir: str,
    u2s_pooling_strength: float | None = None,
    short_history_max_orders: int = 5,
    g3p_strength: float | None = None,
    g3p_paired_only: bool = False,
) -> None:
    config = _load_yaml(config_path)
    dataset_config = _load_yaml(config["experiment"]["dataset_config"])
    train_end = pd.to_datetime(config["protocol"]["train_end"], utc=True)
    print("Loading B2B training data ...", flush=True)
    events, _ = load_b2b(dataset_config)
    training = events[pd.to_datetime(events.timestamp, utc=True) <= train_end].copy()
    users = training.user_id.astype(str).drop_duplicates()
    rows = []

    total_partitions = folds * repeats
    for repeat in range(repeats):
        assignments = {user: _fold(user, folds, repeat) for user in users}
        for fold in range(folds):
            member_ids = {user for user, value in assignments.items() if value != fold}
            nonmember_ids = set(assignments) - member_ids
            members = training[training.user_id.astype(str).isin(member_ids)].copy()
            nonmembers = training[training.user_id.astype(str).isin(nonmember_ids)].copy()
            member_profiles = b2b_user_profiles(members, train_end)
            nonmember_profiles = b2b_user_profiles(nonmembers, train_end)
            real_profiles = pd.concat(
                [member_profiles, nonmember_profiles], ignore_index=True
            )
            labels = np.r_[
                np.ones(len(member_profiles), dtype=int),
                np.zeros(len(nonmember_profiles), dtype=int),
            ]
            activity = real_profiles.orders.map(_activity_label).to_numpy()
            real_sets = user_item_sets(
                pd.concat([members, nonmembers], ignore_index=True)
            )

            if g3p_paired_only:
                variants = [
                    ("G3-U2S", 2, float(u2s_pooling_strength), 0.0),
                    ("G3-P", 2, float(u2s_pooling_strength), float(g3p_strength)),
                ]
            else:
                variants = [
                    (f"G3-U{support}", int(support), 0.0, 0.0)
                    for support in supports
                ]
                if u2s_pooling_strength is not None:
                    variants.append(("G3-U2S", 2, float(u2s_pooling_strength), 0.0))
                if g3p_strength is not None:
                    variants.append((
                        "G3-P", 2, float(u2s_pooling_strength), float(g3p_strength)
                    ))
            for variant, support, pooling_strength, marginal_strength in variants:
                run_seed = int(seed + repeat * 10_000 + fold * 100)
                print(
                    f"  partition {repeat * folds + fold + 1}/{total_partitions} "
                    f"(repeat {repeat + 1}/{repeats}, fold {fold + 1}/{folds}), "
                    f"{variant}, seed={run_seed}",
                    flush=True,
                )
                relation_model = fit_basket_neighbors(
                    members, min_user_support=int(support)
                )
                generator = B2BGenerator(
                    strategy="structure_aware", seed=run_seed,
                    repeat_prior_strength=config["generator"].get(
                        "repeat_prior_strength", 5.0
                    ),
                    cooccurrence_strength=config["generator"].get(
                        "cooccurrence_strength", 0.7
                    ),
                    basket_coherence_strength=config["generator"].get(
                        "basket_coherence_strength", 1.5
                    ),
                    repeat_structure_candidate_dates=config["generator"].get(
                        "repeat_structure_candidate_dates", 12
                    ),
                    basket_neighbor_min_user_support=int(support),
                    short_history_pooling_strength=pooling_strength,
                    short_history_max_orders=int(short_history_max_orders),
                    marginal_popularity_strength=marginal_strength,
                    precomputed_basket_neighbors=relation_model,
                )
                synthetic = generator.fit(members, train_end).generate().events
                synthetic_profiles = b2b_user_profiles(synthetic, train_end)
                distance = standardized_nearest_distances(
                    real_profiles, synthetic_profiles
                )
                nndr = standardized_nearest_distance_ratios(
                    real_profiles, synthetic_profiles
                )
                synthetic_sets = user_item_sets(synthetic)
                similarity = max_jaccard(real_sets, synthetic_sets).reindex(
                    real_profiles.user_id.astype(str)
                )
                weighted_similarity = max_weighted_jaccard(
                    real_sets, synthetic_sets
                ).reindex(real_profiles.user_id.astype(str))
                for stratum in (
                    "all", "orders_1_5", "orders_6_20", "orders_21_plus"
                ):
                    mask = (
                        np.ones(len(real_profiles), dtype=bool)
                        if stratum == "all" else activity == stratum
                    )
                    subset_labels = labels[mask]
                    subset_distance = distance.to_numpy()[mask]
                    subset_nndr = nndr.to_numpy()[mask]
                    subset_similarity = similarity.to_numpy()[mask]
                    subset_weighted_similarity = weighted_similarity.to_numpy()[mask]
                    rows.append({
                        "repeat": repeat, "fold": fold,
                        "partition": repeat * folds + fold,
                        "min_user_support": int(support),
                        "variant": variant,
                        "short_history_pooling_strength": pooling_strength,
                        "short_history_max_orders": int(short_history_max_orders),
                        "marginal_popularity_strength": marginal_strength,
                        "activity_stratum": stratum,
                        "members": int((subset_labels == 1).sum()),
                        "nonmembers": int((subset_labels == 0).sum()),
                        "behavior_distance_auc": roc_auc(
                            subset_labels, -subset_distance
                        ),
                        "behavior_nndr_auc": roc_auc(subset_labels, -subset_nndr),
                        "item_jaccard_auc": roc_auc(
                            subset_labels, subset_similarity
                        ),
                        "weighted_item_jaccard_auc": roc_auc(
                            subset_labels, subset_weighted_similarity
                        ),
                    })

    raw = pd.DataFrame(rows)
    summary = raw.groupby(
        ["min_user_support", "variant", "activity_stratum"], as_index=False
    ).agg(
        repeats=("repeat", "nunique"),
        partitions=("partition", "nunique"),
        behavior_distance_auc_mean=("behavior_distance_auc", "mean"),
        behavior_distance_auc_std=("behavior_distance_auc", "std"),
        behavior_distance_auc_min=("behavior_distance_auc", "min"),
        behavior_distance_auc_max=("behavior_distance_auc", "max"),
        behavior_nndr_auc_mean=("behavior_nndr_auc", "mean"),
        behavior_nndr_auc_std=("behavior_nndr_auc", "std"),
        behavior_nndr_auc_min=("behavior_nndr_auc", "min"),
        behavior_nndr_auc_max=("behavior_nndr_auc", "max"),
        item_jaccard_auc_mean=("item_jaccard_auc", "mean"),
        item_jaccard_auc_std=("item_jaccard_auc", "std"),
        item_jaccard_auc_min=("item_jaccard_auc", "min"),
        item_jaccard_auc_max=("item_jaccard_auc", "max"),
        weighted_item_jaccard_auc_mean=("weighted_item_jaccard_auc", "mean"),
        weighted_item_jaccard_auc_std=("weighted_item_jaccard_auc", "std"),
        weighted_item_jaccard_auc_min=("weighted_item_jaccard_auc", "min"),
        weighted_item_jaccard_auc_max=("weighted_item_jaccard_auc", "max"),
    )
    attack_metrics = (
        "behavior_distance_auc", "behavior_nndr_auc", "item_jaccard_auc",
        "weighted_item_jaccard_auc",
    )
    repeat_means = raw.groupby(
        ["repeat", "min_user_support", "variant", "activity_stratum"],
        as_index=False,
    )[list(attack_metrics)].mean()
    repeat_uncertainty = repeat_means.groupby(
        ["min_user_support", "variant", "activity_stratum"], as_index=False
    ).agg(**{
        f"{metric}_repeat_std": (metric, "std") for metric in attack_metrics
    })
    summary = summary.merge(
        repeat_uncertainty,
        on=["min_user_support", "variant", "activity_stratum"],
        how="left", validate="one_to_one",
    )
    for metric in attack_metrics:
        summary[f"{metric}_ci95_half_width"] = (
            1.96 * summary[f"{metric}_repeat_std"] / np.sqrt(summary.repeats)
        )

    baseline = raw[raw.variant == "G3-U1"][
        ["repeat", "fold", "activity_stratum", "behavior_distance_auc",
         "behavior_nndr_auc", "item_jaccard_auc", "weighted_item_jaccard_auc"]
    ].rename(columns={
        metric: f"u1_{metric}" for metric in (
            "behavior_distance_auc", "behavior_nndr_auc", "item_jaccard_auc",
            "weighted_item_jaccard_auc",
        )
    })
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output / "membership_support_folds.csv", index=False)
    repeat_means.to_csv(output / "membership_support_repeat_means.csv", index=False)
    summary.to_csv(output / "membership_support_summary.csv", index=False)
    if not baseline.empty:
        paired = raw.merge(
            baseline, on=["repeat", "fold", "activity_stratum"],
            how="left", validate="many_to_one",
        )
        for metric in attack_metrics:
            paired[f"delta_vs_u1_{metric}"] = paired[metric] - paired[f"u1_{metric}"]
        paired_long = paired.melt(
            id_vars=["repeat", "fold", "partition", "min_user_support", "variant",
                     "activity_stratum", "members", "nonmembers"],
            value_vars=[f"delta_vs_u1_{metric}" for metric in attack_metrics],
            var_name="metric", value_name="delta_vs_u1",
        )
        paired_long["metric"] = paired_long.metric.str.removeprefix("delta_vs_u1_")
        paired_long.to_csv(
            output / "membership_support_paired_differences.csv", index=False
        )

    if {"G3-U2S", "G3-P"}.issubset(set(raw.variant)):
        comparison_rows = []
        keys = ["repeat", "fold", "partition", "activity_stratum"]
        for metric in attack_metrics:
            wide = raw.pivot(index=keys, columns="variant", values=metric)
            delta = wide["G3-P"] - wide["G3-U2S"]
            fold_rows = delta.rename("candidate_minus_baseline").reset_index()
            fold_rows["metric"] = metric
            comparison_rows.append(fold_rows)
        g3p_paired = pd.concat(comparison_rows, ignore_index=True)
        repeat_means_g3p = g3p_paired.groupby(
            ["repeat", "activity_stratum", "metric"], as_index=False
        ).candidate_minus_baseline.mean()
        g3p_summary = g3p_paired.groupby(
            ["activity_stratum", "metric"], as_index=False
        ).agg(
            partitions=("partition", "nunique"),
            delta_mean=("candidate_minus_baseline", "mean"),
            delta_std=("candidate_minus_baseline", "std"),
            delta_min=("candidate_minus_baseline", "min"),
            delta_max=("candidate_minus_baseline", "max"),
        )
        repeat_uncertainty_g3p = repeat_means_g3p.groupby(
            ["activity_stratum", "metric"], as_index=False
        ).agg(
            repeats=("repeat", "nunique"),
            delta_repeat_std=("candidate_minus_baseline", "std"),
        )
        g3p_summary = g3p_summary.merge(
            repeat_uncertainty_g3p, on=["activity_stratum", "metric"],
            how="left", validate="one_to_one",
        )
        g3p_summary["delta_ci95_half_width"] = (
            1.96 * g3p_summary.delta_repeat_std / np.sqrt(g3p_summary.repeats)
        )
        g3p_summary["delta_ci95_upper"] = (
            g3p_summary.delta_mean + g3p_summary.delta_ci95_half_width
        )
        g3p_paired.to_csv(output / "membership_g3p_paired_folds.csv", index=False)
        g3p_summary.to_csv(output / "membership_g3p_paired_summary.csv", index=False)
    (output / "manifest.json").write_text(json.dumps({
        "scope": "empirical_user_level_membership_audit_no_formal_guarantee",
        "folds": int(folds), "repeats": int(repeats),
        "partitions": int(total_partitions), "base_seed": int(seed),
        "supports": list(map(int, supports)),
        "u2s_pooling_strength": u2s_pooling_strength,
        "short_history_max_orders": int(short_history_max_orders),
        "g3p_strength": g3p_strength,
        "g3p_paired_only": bool(g3p_paired_only),
        "training_users": int(training.user_id.nunique()),
        "test_window_used": False,
        "weighted_item_weights_source": "synthetic_release_only",
    }, indent=2), encoding="utf-8")
    print(f"Membership support audit completed: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired user-level membership audit for G3 support variants"
    )
    parser.add_argument("--config", default="configs/experiments/b2b_generators.yaml")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=12100)
    parser.add_argument("--supports", nargs="+", type=int, default=[1, 2])
    parser.add_argument(
        "--u2s-pooling-strength", type=float,
        help="Also audit G3-U2S with this non-negative partial-pooling strength",
    )
    parser.add_argument("--short-history-max-orders", type=int, default=5)
    parser.add_argument("--g3p-strength", type=float)
    parser.add_argument(
        "--g3p-paired-only", action="store_true",
        help="Audit only the paired G3-U2S and G3-P variants",
    )
    parser.add_argument(
        "--output-dir",
        default="results/privacy_utility_sensitivity/b2b/membership_support",
    )
    args = parser.parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if any(value < 1 for value in args.supports):
        raise ValueError("All --supports values must be positive")
    if args.u2s_pooling_strength is not None and args.u2s_pooling_strength <= 0:
        raise ValueError("--u2s-pooling-strength must be positive")
    if args.short_history_max_orders < 1:
        raise ValueError("--short-history-max-orders must be positive")
    if args.g3p_strength is not None and args.g3p_strength <= 0:
        raise ValueError("--g3p-strength must be positive")
    if args.g3p_paired_only and (
        args.u2s_pooling_strength is None or args.g3p_strength is None
    ):
        raise ValueError(
            "--g3p-paired-only requires --u2s-pooling-strength and --g3p-strength"
        )
    run(
        args.config, args.folds, args.repeats, args.seed,
        args.supports, args.output_dir, args.u2s_pooling_strength,
        args.short_history_max_orders, args.g3p_strength, args.g3p_paired_only,
    )


if __name__ == "__main__":
    main()
