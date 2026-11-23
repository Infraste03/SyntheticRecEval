from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_prime_pantry
from synthetic_rec_eval.evaluation import prime_user_profiles, review_activity_stratum, roc_auc
from synthetic_rec_eval.generators import PrimePantryGenerator


FEATURES = [
    "events", "unique_items", "history_span_days", "recency_days",
    "rating_mean", "repeat_rate",
]


def load_yaml(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def fold_for(user: str, folds: int, repeat: int) -> int:
    digest = hashlib.sha256(f"prime-membership|{repeat}|{user}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % folds


def stable_sample(values: list[str], limit: int, token: str) -> list[str]:
    return sorted(
        values, key=lambda value: hashlib.sha256(f"{token}|{value}".encode()).digest()
    )[:limit]


def nearest_profile_distance(query: pd.DataFrame, reference: pd.DataFrame) -> np.ndarray:
    combined = pd.concat([query[FEATURES], reference[FEATURES]], ignore_index=True).astype(float)
    center = combined.median()
    scale = combined.quantile(.75) - combined.quantile(.25)
    scale = scale.mask(scale == 0, combined.std(ddof=0)).replace(0, 1).fillna(1)
    left = ((query[FEATURES].astype(float) - center) / scale).to_numpy()
    right = ((reference[FEATURES].astype(float) - center) / scale).to_numpy()
    right_norm = np.sum(right * right, axis=1)
    result = np.empty(len(left), dtype=float)
    for start in range(0, len(left), 128):
        block = left[start:start + 128]
        squared = (
            np.sum(block * block, axis=1)[:, None] + right_norm[None, :]
            - 2 * block @ right.T
        )
        result[start:start + len(block)] = np.sqrt(np.maximum(squared.min(axis=1), 0))
    return result


def item_sets(events: pd.DataFrame) -> dict[str, set[str]]:
    unique = events[["user_id", "item_id"]].drop_duplicates()
    return {
        str(user): set(group.item_id.astype(str))
        for user, group in unique.groupby("user_id", sort=False)
    }


def nearest_jaccard(query: dict[str, set[str]], reference: dict[str, set[str]]) -> np.ndarray:
    inverted: dict[str, list[set[str]]] = {}
    exact = {frozenset(values) for values in reference.values()}
    frequency: dict[str, int] = {}
    for values in reference.values():
        for item in values:
            inverted.setdefault(item, []).append(values)
            frequency[item] = frequency.get(item, 0) + 1
    scores = []
    for values in query.values():
        if frozenset(values) in exact:
            scores.append(1.0)
            continue
        candidates: dict[int, set[str]] = {}
        for item in sorted(values, key=lambda x: frequency.get(x, 0))[:3]:
            for candidate in inverted.get(item, []):
                candidates[id(candidate)] = candidate
        scores.append(max(
            (len(values & candidate) / len(values | candidate) for candidate in candidates.values()),
            default=0.0,
        ))
    return np.asarray(scores, dtype=float)


def run(config_path: str, folds: int, repeats: int, seed: int, max_users: int, output_dir: str):
    config = load_yaml(config_path)
    settings = config["consolidation"]
    generator_config = load_yaml(settings["generator_config"])
    cutoff = pd.to_datetime(config["protocol"]["train_end"], utc=True)
    events, _ = load_prime_pantry(load_yaml(settings["dataset_config"]))
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    training = events[events.timestamp <= cutoff].copy()
    all_users = training.user_id.astype(str).drop_duplicates().tolist()
    full_profiles = prime_user_profiles(training, cutoff)
    full_profiles["activity_stratum"] = review_activity_stratum(
        full_profiles.events
    ).to_numpy()
    user_strata = full_profiles.set_index(
        full_profiles.user_id.astype(str)
    ).activity_stratum.to_dict()
    strata_order = ["events_1", "events_2_5", "events_6_20", "events_21_plus"]
    rows = []
    total = folds * repeats
    for repeat in range(repeats):
        assignments = {user: fold_for(user, folds, repeat) for user in all_users}
        for fold in range(folds):
            partition = repeat * folds + fold
            member_ids = {user for user, value in assignments.items() if value != fold}
            nonmember_ids = set(assignments) - member_ids
            members = training[training.user_id.astype(str).isin(member_ids)].copy()
            run_seed = seed + repeat * 10000 + fold * 100
            print(
                f"Partition {partition + 1}/{total}: fitting G1/G2 on members, seed={run_seed}",
                flush=True,
            )
            member_sample, nonmember_sample = [], []
            for stratum in strata_order:
                eligible_members = [
                    user for user in member_ids if user_strata[user] == stratum
                ]
                eligible_nonmembers = [
                    user for user in nonmember_ids if user_strata[user] == stratum
                ]
                # Equal class sizes within every stratum prevent activity prevalence
                # from becoming an unintended membership signal.
                sample_size = min(
                    max_users, len(eligible_members), len(eligible_nonmembers)
                )
                member_sample.extend(stable_sample(
                    eligible_members, sample_size,
                    f"m|{repeat}|{fold}|{stratum}",
                ))
                nonmember_sample.extend(stable_sample(
                    eligible_nonmembers, sample_size,
                    f"n|{repeat}|{fold}|{stratum}",
                ))
            query_ids = member_sample + nonmember_sample
            query_events = training[training.user_id.astype(str).isin(query_ids)].copy()
            query_profiles = prime_user_profiles(query_events, cutoff).set_index("user_id").loc[query_ids].reset_index()
            query_sets_all = item_sets(query_events)
            query_sets = {user: query_sets_all[user] for user in query_ids}
            labels = np.r_[np.ones(len(member_sample), int), np.zeros(len(nonmember_sample), int)]
            strata = review_activity_stratum(query_profiles.events).to_numpy()
            for strategy in ["aggregate", "behavior_aware"]:
                synthetic = PrimePantryGenerator(strategy, run_seed).fit(members, cutoff).generate().events
                synth_profiles = prime_user_profiles(synthetic, cutoff)
                distance = nearest_profile_distance(query_profiles, synth_profiles)
                similarity = nearest_jaccard(query_sets, item_sets(synthetic))
                for stratum in ["all", *strata_order]:
                    mask = np.ones(len(labels), bool) if stratum == "all" else strata == stratum
                    rows.append({
                        "repeat": repeat, "fold": fold, "partition": partition,
                        "variant": "G1" if strategy == "aggregate" else "G2",
                        "activity_stratum": stratum,
                        "members": int(labels[mask].sum()),
                        "nonmembers": int(mask.sum() - labels[mask].sum()),
                        "behavior_distance_auc": roc_auc(labels[mask], -distance[mask]),
                        "item_jaccard_auc": roc_auc(labels[mask], similarity[mask]),
                    })
    raw = pd.DataFrame(rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output / "membership_partitions.csv", index=False)
    repeat_means = raw.groupby(
        ["repeat", "variant", "activity_stratum"], as_index=False
    )[["behavior_distance_auc", "item_jaccard_auc"]].mean()
    repeat_means.to_csv(output / "membership_repeat_means.csv", index=False)
    summary = raw.groupby(["variant", "activity_stratum"], as_index=False).agg(
        repeats=("repeat", "nunique"), partitions=("partition", "nunique"),
        behavior_distance_auc_mean=("behavior_distance_auc", "mean"),
        behavior_distance_auc_std=("behavior_distance_auc", "std"),
        item_jaccard_auc_mean=("item_jaccard_auc", "mean"),
        item_jaccard_auc_std=("item_jaccard_auc", "std"),
    )
    for metric in ["behavior_distance_auc", "item_jaccard_auc"]:
        uncertainty = repeat_means.groupby(["variant", "activity_stratum"])[metric].std()
        summary[f"{metric}_repeat_std"] = [
            uncertainty.get((row.variant, row.activity_stratum), math.nan)
            for row in summary.itertuples()
        ]
        summary[f"{metric}_ci95_half_width"] = (
            1.96 * summary[f"{metric}_repeat_std"] / np.sqrt(summary.repeats)
        )
    summary.to_csv(output / "membership_summary.csv", index=False)
    manifest = {
        "status": "PASS", "folds": folds, "repeats": repeats,
        "maximum_members_and_nonmembers_per_stratum_partition": max_users,
        "sampling": "equal member/non-member counts within each activity stratum",
        "generator_selection_or_tuning_performed": False,
        "test_window_used": False,
        "interpretation": "empirical membership-risk audit; not a formal privacy guarantee",
    }
    (output / "membership_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "output_dir": str(output)}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/prime_pantry_generalization.yaml")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=22100)
    parser.add_argument("--max-users", type=int, default=1000)
    parser.add_argument("--output-dir", default="results/releases/prime_pantry/generalization_v1/membership_audit")
    args = parser.parse_args()
    if args.folds < 2 or args.repeats < 1 or args.max_users < 10:
        parser.error("Require folds>=2, repeats>=1 and max-users>=10")
    run(args.config, args.folds, args.repeats, args.seed, args.max_users, args.output_dir)


if __name__ == "__main__":
    main()
