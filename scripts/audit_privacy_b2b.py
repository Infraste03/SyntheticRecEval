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
    PROFILE_FEATURES, basket_near_copy_summary, b2b_user_profiles,
    max_jaccard, roc_auc, standardized_nearest_distances, user_item_sets,
)
from synthetic_rec_eval.generators import B2BGenerator
from synthetic_rec_eval.generators.structure import fit_basket_neighbors

STRATEGIES = ["aggregate", "behavior_aware", "structure_aware"]


def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _fold(value: str, folds: int) -> int:
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % folds


def _distribution_rows(generator: str, metric: str, values: pd.Series) -> list[dict]:
    return [
        {"generator": generator, "metric": f"{metric}_{name}", "value": float(value)}
        for name, value in {
            "median": values.median(), "q90": values.quantile(0.90),
            "q95": values.quantile(0.95), "max": values.max(),
        }.items()
    ]


def _activity_label(orders: float) -> str:
    return "orders_1_5" if orders <= 5 else "orders_6_20" if orders <= 20 else "orders_21_plus"


def _exact_item_set_match_rows(
    training: pd.DataFrame, synthetic: pd.DataFrame, train_end,
    seed: int, strategy: str,
) -> list[dict]:
    real_sets = user_item_sets(training)
    synthetic_sets = user_item_sets(synthetic)
    real_profiles = b2b_user_profiles(training, train_end).set_index(
        "user_id", drop=False
    )
    synthetic_profiles = b2b_user_profiles(synthetic, train_end).set_index(
        "user_id", drop=False
    )
    real_by_signature: dict[frozenset[str], list[str]] = {}
    for user_id, items in real_sets.items():
        real_by_signature.setdefault(frozenset(items), []).append(user_id)
    rows = []
    for synthetic_user, items in synthetic_sets.items():
        real_users = real_by_signature.get(frozenset(items), [])
        if not real_users:
            continue
        synthetic_profile = synthetic_profiles.loc[synthetic_user]
        matched = real_profiles.loc[real_users]
        if isinstance(matched, pd.Series):
            matched = matched.to_frame().T
        rows.append({
            "seed": int(seed), "generator": strategy,
            "distinct_items": len(items),
            "synthetic_orders": int(synthetic_profile.orders),
            "synthetic_interactions": int(synthetic_profile.interactions),
            "matching_real_profiles": len(real_users),
            "real_orders_min": int(matched.orders.min()),
            "real_orders_max": int(matched.orders.max()),
            "real_interactions_min": int(matched.interactions.min()),
            "real_interactions_max": int(matched.interactions.max()),
        })
    return rows


def _existing_release_audit(
    training: pd.DataFrame, generated: dict[str, pd.DataFrame], train_end, seed: int,
) -> pd.DataFrame:
    real_profiles = b2b_user_profiles(training, train_end)
    real_sets = user_item_sets(training)
    real_loo_distance = standardized_nearest_distances(
        real_profiles, real_profiles, exclude_same_ids=True
    )
    rows = []
    for strategy, synthetic in generated.items():
        profiles = b2b_user_profiles(synthetic, train_end)
        trajectory_similarity = max_jaccard(user_item_sets(synthetic), real_sets)
        behavior_distance = standardized_nearest_distances(profiles, real_profiles)
        rows.extend(_distribution_rows(strategy, "trajectory_max_jaccard", trajectory_similarity))
        rows.extend(_distribution_rows(strategy, "behavior_nearest_distance", behavior_distance))
        profile_activity = profiles.set_index(profiles.user_id.astype(str)).orders.map(
            _activity_label
        )
        for activity in ("orders_1_5", "orders_6_20", "orders_21_plus"):
            user_ids = profile_activity.index[profile_activity == activity]
            trajectory_subset = trajectory_similarity.reindex(user_ids).dropna()
            distance_subset = behavior_distance.reindex(user_ids).dropna()
            rows.extend(_distribution_rows(
                strategy, f"trajectory_max_jaccard_{activity}", trajectory_subset
            ))
            rows.extend(_distribution_rows(
                strategy, f"behavior_nearest_distance_{activity}", distance_subset
            ))
        rows.append({
            "generator": strategy,
            "metric": "behavior_distance_ratio_to_real_leave_one_out",
            "value": float(behavior_distance.median() / real_loo_distance.median()),
        })
        rows.append({
            "generator": strategy,
            "metric": "trajectory_fraction_ge_0_50",
            "value": float((trajectory_similarity >= 0.50).mean()),
        })
        rows.append({
            "generator": strategy,
            "metric": "trajectory_fraction_ge_0_80",
            "value": float((trajectory_similarity >= 0.80).mean()),
        })
        synthetic_sets = user_item_sets(synthetic)
        item_counts = pd.Series(
            {user_id: len(items) for user_id, items in synthetic_sets.items()},
            dtype=int,
        )
        for minimum_items in (1, 2, 5, 10):
            eligible = item_counts.index[item_counts >= minimum_items]
            subset = trajectory_similarity.reindex(eligible).dropna()
            rows.append({
                "generator": strategy,
                "metric": f"trajectory_item_set_max_jaccard_min_items_{minimum_items}",
                "value": float(subset.max()) if len(subset) else float("nan"),
            })
            rows.append({
                "generator": strategy,
                "metric": f"trajectory_exact_item_set_count_min_items_{minimum_items}",
                "value": float((subset == 1.0).sum()),
            })
        fingerprint = profiles[PROFILE_FEATURES].round(6).astype(str).agg("|".join, axis=1)
        rows.append({
            "generator": strategy, "metric": "unique_behavior_fingerprint_rate",
            "value": float((~fingerprint.duplicated(keep=False)).mean()),
        })
        rows.extend(
            {"generator": strategy, "metric": metric, "value": value}
            for metric, value in basket_near_copy_summary(training, synthetic).items()
        )
    result = pd.DataFrame(rows)
    result.insert(0, "seed", int(seed))
    return result


def _membership_audit(
    training: pd.DataFrame, train_end, config: dict, folds: int, seed: int,
) -> pd.DataFrame:
    users = training.user_id.astype(str).drop_duplicates()
    assignments = {user: _fold(user, folds) for user in users}
    rows = []
    for fold in range(folds):
        member_ids = {user for user, value in assignments.items() if value != fold}
        nonmember_ids = set(assignments) - member_ids
        members = training[training.user_id.astype(str).isin(member_ids)].copy()
        nonmembers = training[training.user_id.astype(str).isin(nonmember_ids)].copy()
        member_profiles = b2b_user_profiles(members, train_end)
        nonmember_profiles = b2b_user_profiles(nonmembers, train_end)
        real_profiles = pd.concat([member_profiles, nonmember_profiles], ignore_index=True)
        labels = np.r_[np.ones(len(member_profiles), dtype=int), np.zeros(len(nonmember_profiles), dtype=int)]
        real_sets = user_item_sets(pd.concat([members, nonmembers], ignore_index=True))
        member_relation = fit_basket_neighbors(members)
        for strategy_index, strategy in enumerate(STRATEGIES):
            run_seed = int(seed + fold * 100 + strategy_index)
            print(
                f"  membership fold {fold + 1}/{folds}, {strategy}, seed={run_seed}",
                flush=True,
            )
            generator = B2BGenerator(
                strategy=strategy, seed=run_seed,
                repeat_prior_strength=config.get("repeat_prior_strength", 5.0),
                cooccurrence_strength=config.get("cooccurrence_strength", 0.7),
                basket_coherence_strength=config.get("basket_coherence_strength", 1.5),
                repeat_structure_candidate_dates=config.get(
                    "repeat_structure_candidate_dates", 12
                ),
                precomputed_basket_neighbors=(
                    member_relation if strategy == "structure_aware" else None
                ),
            )
            synthetic = generator.fit(members, train_end).generate().events
            synthetic_profiles = b2b_user_profiles(synthetic, train_end)
            distance = standardized_nearest_distances(real_profiles, synthetic_profiles)
            similarity = max_jaccard(real_sets, user_item_sets(synthetic)).reindex(
                real_profiles.user_id.astype(str)
            )
            activity = real_profiles.orders.map(_activity_label).to_numpy()
            for activity_stratum in (
                "all", "orders_1_5", "orders_6_20", "orders_21_plus"
            ):
                mask = (
                    np.ones(len(real_profiles), dtype=bool)
                    if activity_stratum == "all" else activity == activity_stratum
                )
                subset_labels = labels[mask]
                subset_distance = distance.to_numpy()[mask]
                subset_similarity = similarity.to_numpy()[mask]
                member_mask = subset_labels == 1
                nonmember_mask = subset_labels == 0
                rows.append({
                    "fold": fold, "generator": strategy,
                    "activity_stratum": activity_stratum,
                    "members": int(member_mask.sum()),
                    "nonmembers": int(nonmember_mask.sum()),
                    "behavior_distance_auc": roc_auc(subset_labels, -subset_distance),
                    "item_jaccard_auc": roc_auc(subset_labels, subset_similarity),
                    "member_behavior_distance_median": float(
                        np.median(subset_distance[member_mask]) if member_mask.any() else np.nan
                    ),
                    "nonmember_behavior_distance_median": float(
                        np.median(subset_distance[nonmember_mask]) if nonmember_mask.any() else np.nan
                    ),
                    "member_item_jaccard_median": float(
                        np.median(subset_similarity[member_mask]) if member_mask.any() else np.nan
                    ),
                    "nonmember_item_jaccard_median": float(
                        np.median(subset_similarity[nonmember_mask]) if nonmember_mask.any() else np.nan
                    ),
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Empirical user-level privacy audit for B2B generators")
    parser.add_argument("--config", default="configs/experiments/b2b_generators.yaml")
    parser.add_argument(
        "--synthetic-seeds", nargs="+", type=int,
        help="Release seeds to audit; default: all seeds registered in the config",
    )
    parser.add_argument("--membership-folds", type=int, default=5)
    parser.add_argument("--membership-seed", type=int, default=9100)
    parser.add_argument(
        "--skip-membership", action="store_true",
        help="Refresh release-risk diagnostics without rerunning shadow generators",
    )
    parser.add_argument("--output-dir", default="results/privacy_audit_b2b")
    args = parser.parse_args()
    if args.membership_folds < 2:
        raise ValueError("--membership-folds must be at least 2")

    experiment = _load_yaml(args.config)
    dataset_config = _load_yaml(experiment["experiment"]["dataset_config"])
    train_end = pd.to_datetime(experiment["protocol"]["train_end"], utc=True)
    print("Loading B2B training data ...", flush=True)
    events, _ = load_b2b(dataset_config)
    training = events[pd.to_datetime(events.timestamp, utc=True) <= train_end].copy()
    release_seeds = args.synthetic_seeds or experiment["experiment"]["seeds"]
    release_frames = []
    exact_match_rows = []
    print(f"Auditing {len(release_seeds)} released synthetic seed(s) ...", flush=True)
    for seed_index, release_seed in enumerate(release_seeds, start=1):
        print(f"  release seed {seed_index}/{len(release_seeds)}: {release_seed}", flush=True)
        seed_dir = (
            Path(experiment["experiment"]["output_dir"])
            / f"seed_{int(release_seed):06d}"
        )
        generated = {
            strategy: pd.read_parquet(seed_dir / f"{strategy}.parquet")
            for strategy in STRATEGIES
        }
        release_frames.append(
            _existing_release_audit(
                training, generated, train_end, int(release_seed)
            )
        )
        for strategy, synthetic in generated.items():
            exact_match_rows.extend(_exact_item_set_match_rows(
                training, synthetic, train_end, int(release_seed), strategy
            ))
    release_risk = pd.concat(release_frames, ignore_index=True)
    release_summary = release_risk.groupby(
        ["generator", "metric"], as_index=False
    ).agg(
        n_seeds=("seed", "nunique"), value_mean=("value", "mean"),
        value_std=("value", "std"), value_min=("value", "min"),
        value_max=("value", "max"),
    )
    membership = membership_summary = None
    if not args.skip_membership:
        print("Running user-level shadow membership experiments ...", flush=True)
        membership = _membership_audit(
            training, train_end, experiment["generator"],
            args.membership_folds, args.membership_seed,
        )
        membership_summary = membership.groupby(
            ["generator", "activity_stratum"], as_index=False
        ).agg(
            folds=("fold", "nunique"),
            behavior_distance_auc_mean=("behavior_distance_auc", "mean"),
            behavior_distance_auc_std=("behavior_distance_auc", "std"),
            item_jaccard_auc_mean=("item_jaccard_auc", "mean"),
            item_jaccard_auc_std=("item_jaccard_auc", "std"),
            behavior_distance_auc_min=("behavior_distance_auc", "min"),
            behavior_distance_auc_max=("behavior_distance_auc", "max"),
            item_jaccard_auc_min=("item_jaccard_auc", "min"),
            item_jaccard_auc_max=("item_jaccard_auc", "max"),
        )
        membership_summary["behavior_distance_auc_ci95_half_width"] = (
            1.96 * membership_summary.behavior_distance_auc_std
            / np.sqrt(membership_summary.folds)
        )
        membership_summary["item_jaccard_auc_ci95_half_width"] = (
            1.96 * membership_summary.item_jaccard_auc_std
            / np.sqrt(membership_summary.folds)
        )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    release_risk.to_csv(output / "release_disclosure_risk_all_seeds.csv", index=False)
    release_summary.to_csv(output / "release_disclosure_risk_summary.csv", index=False)
    pd.DataFrame(exact_match_rows).to_csv(
        output / "trajectory_exact_item_set_matches.csv", index=False
    )
    if membership is not None and membership_summary is not None:
        membership.to_csv(output / "membership_inference_folds.csv", index=False)
        membership_summary.to_csv(output / "membership_inference_summary.csv", index=False)
    (output / "manifest.json").write_text(json.dumps({
        "scope": "empirical_audit_no_formal_privacy_guarantee",
        "unit": "complete_customer_history",
        "training_users": int(training.user_id.nunique()),
        "synthetic_seeds": list(map(int, release_seeds)),
        "membership_folds": args.membership_folds,
        "membership_skipped": bool(args.skip_membership),
        "test_window_used": False,
    }, indent=2), encoding="utf-8")
    print(f"Privacy audit completed: {output}", flush=True)


if __name__ == "__main__":
    main()
