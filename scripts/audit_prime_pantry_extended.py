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
from synthetic_rec_eval.evaluation import (
    jensen_shannon_distance, ks_distance, prime_user_profiles,
    review_activity_stratum, wasserstein_1d,
)

LABELS = {"aggregate": "G1", "behavior_aware": "G2", "structure_aware": "G3-T"}


def load_yaml(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def stable_sample(values: list[str], limit: int, token: str) -> list[str]:
    return sorted(
        values, key=lambda value: hashlib.sha256(f"{token}|{value}".encode()).digest()
    )[:limit]


def item_sets(events: pd.DataFrame) -> dict[str, set[str]]:
    unique = events[["user_id", "item_id"]].drop_duplicates()
    return {
        str(user): set(group.item_id.astype(str))
        for user, group in unique.groupby("user_id", sort=False)
    }


def near_history_rows(
    real_sets: dict[str, set[str]], synthetic_sets: dict[str, set[str]],
    synthetic_strata: dict[str, str], limit: int, token: str,
) -> list[dict]:
    inverted: dict[str, list[set[str]]] = {}
    frequencies: dict[str, int] = {}
    exact = {frozenset(values) for values in real_sets.values()}
    for values in real_sets.values():
        for item in values:
            inverted.setdefault(item, []).append(values)
            frequencies[item] = frequencies.get(item, 0) + 1
    n_users = len(real_sets)
    weights = {
        item: math.log((n_users + 1) / (count + 1)) + 1
        for item, count in frequencies.items()
    }
    default_weight = max(weights.values(), default=1.0)
    rows = []
    for stratum in ["events_1", "events_2_5", "events_6_20", "events_21_plus"]:
        ids = [user for user in synthetic_sets if synthetic_strata[user] == stratum]
        selected = stable_sample(ids, limit, f"{token}|{stratum}")
        jac, weighted, copied = [], [], []
        for user in selected:
            query = synthetic_sets[user]
            is_exact = frozenset(query) in exact
            copied.append(float(is_exact))
            if is_exact:
                jac.append(1.0)
                weighted.append(1.0)
                continue
            candidates: dict[int, set[str]] = {}
            for item in sorted(query, key=lambda x: frequencies.get(x, 0))[:3]:
                for candidate in inverted.get(item, []):
                    candidates[id(candidate)] = candidate
            best, best_weighted = 0.0, 0.0
            for candidate in candidates.values():
                union = query | candidate
                best = max(best, len(query & candidate) / len(union))
                numerator = sum(weights.get(item, default_weight) for item in query & candidate)
                denominator = sum(weights.get(item, default_weight) for item in union)
                best_weighted = max(best_weighted, numerator / denominator)
            jac.append(best)
            weighted.append(best_weighted)
        for metric, values in {
            "exact_item_set_copy_rate": copied,
            "nearest_item_set_jaccard_mean": jac,
            "nearest_item_set_jaccard_q95": [np.quantile(jac, .95)] if jac else [],
            "nearest_weighted_jaccard_mean": weighted,
            "nearest_weighted_jaccard_q95": [np.quantile(weighted, .95)] if weighted else [],
        }.items():
            rows.append({
                "activity_stratum": stratum, "metric": metric,
                "sampled_users": len(selected),
                "value": float(np.mean(values)) if values else math.nan,
            })
    return rows


def temporal_values(events: pd.DataFrame, cutoff) -> dict[str, pd.Series]:
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    profile = prime_user_profiles(frame, cutoff)
    ordered = frame[["user_id", "timestamp", "event_id"]].sort_values(
        ["user_id", "timestamp", "event_id"]
    )
    gaps = ordered.groupby("user_id").timestamp.diff().dt.total_seconds().div(86400)
    return {
        "events_per_user": profile.events,
        "unique_items_per_user": profile.unique_items,
        "recency_days": profile.recency_days,
        "history_span_days": profile.history_span_days,
        "rating_mean_per_user": profile.rating_mean,
        "repeat_rate_per_user": profile.repeat_rate,
        "inter_event_gap_days": gaps.dropna(),
    }


def monthly_counts(events: pd.DataFrame) -> pd.Series:
    timestamp = pd.to_datetime(events.timestamp, utc=True)
    # UTC is established before extracting the calendar month.  Formatting the
    # UTC month directly avoids pandas' harmless timezone-drop warning from
    # ``to_period`` while retaining exactly the same month bins.
    return timestamp.dt.strftime("%Y-%m").value_counts()


def rating_by_stratum(events: pd.DataFrame) -> pd.DataFrame:
    counts = events.groupby("user_id").size()
    strata = review_activity_stratum(counts)
    frame = events.copy()
    frame["stratum"] = frame.user_id.map(strata)
    return frame.groupby("stratum").rating.agg(["count", "mean", "std"]).reset_index()


def main_run(config_path: str, max_privacy_users: int) -> None:
    config = load_yaml(config_path)
    settings = config["consolidation"]
    generator_config = load_yaml(settings["generator_config"])
    cutoff = pd.to_datetime(config["protocol"]["train_end"], utc=True)
    events, _ = load_prime_pantry(load_yaml(settings["dataset_config"]))
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    real = events[events.timestamp <= cutoff].copy()
    real_profiles = prime_user_profiles(real, cutoff)
    real_values = temporal_values(real, cutoff)
    real_months = monthly_counts(real)
    real_sets = item_sets(real)
    real_rating = rating_by_stratum(real).set_index("stratum")
    output = Path(settings["output_dir"]) / "extended_audit"
    output.mkdir(parents=True, exist_ok=True)
    artifacts = Path(settings["artifacts_dir"])
    seeds = [int(x) for x in generator_config["experiment"]["seeds"]]
    strategies = settings["official_variants"] + settings["exploratory_variants"]
    distribution_rows, temporal_rows, rating_rows, privacy_rows = [], [], [], []
    win_rows = []
    per_seed_errors: dict[tuple[int, str, str], float] = {}
    for index, seed in enumerate(seeds, 1):
        print(f"Seed {index}/{len(seeds)}: {seed}", flush=True)
        for strategy in strategies:
            label = LABELS[strategy]
            synthetic = pd.read_parquet(
                artifacts / f"seed_{seed:06d}" / f"{strategy}.parquet"
            )
            synthetic["timestamp"] = pd.to_datetime(synthetic.timestamp, utc=True)
            synth_values = temporal_values(synthetic, cutoff)
            for metric, real_series in real_values.items():
                ks = ks_distance(real_series, synth_values[metric])
                wd = wasserstein_1d(real_series, synth_values[metric])
                distribution_rows.extend([
                    {"seed": seed, "variant": label, "metric": metric, "distance": "KS", "value": ks},
                    {"seed": seed, "variant": label, "metric": metric, "distance": "Wasserstein", "value": wd},
                ])
                per_seed_errors[(seed, strategy, f"{metric}_KS")] = ks
            synth_months = monthly_counts(synthetic)
            monthly_js = jensen_shannon_distance(real_months, synth_months)
            temporal_rows.append({
                "seed": seed, "variant": label,
                "metric": "monthly_activity_js_distance", "value": monthly_js,
            })
            ordered = synthetic.sort_values(["user_id", "timestamp", "event_id"])
            gaps = ordered.groupby("user_id").timestamp.diff().dt.total_seconds().div(86400).dropna()
            real_gaps = real_values["inter_event_gap_days"]
            for quantile in [.10, .25, .50, .75, .90]:
                temporal_rows.append({
                    "seed": seed, "variant": label,
                    "metric": f"inter_event_gap_q{int(quantile * 100):02d}_days",
                    "real": float(real_gaps.quantile(quantile)),
                    "value": float(gaps.quantile(quantile)),
                })
            synth_rating = rating_by_stratum(synthetic).set_index("stratum")
            for stratum in real_rating.index:
                for metric in ["mean", "std"]:
                    real_value = float(real_rating.loc[stratum, metric])
                    value = float(synth_rating.loc[stratum, metric])
                    rating_rows.append({
                        "seed": seed, "variant": label, "activity_stratum": stratum,
                        "metric": f"rating_{metric}", "real": real_value,
                        "synthetic": value, "absolute_error": abs(value - real_value),
                    })
            synth_profiles = prime_user_profiles(synthetic, cutoff).set_index("user_id")
            synth_strata = review_activity_stratum(synth_profiles.events).to_dict()
            rows = near_history_rows(
                real_sets, item_sets(synthetic), synth_strata,
                max_privacy_users, f"seed-{seed}|{strategy}",
            )
            for row in rows:
                privacy_rows.append({"seed": seed, "variant": label, **row})

    primary = [
        "recency_days_KS", "history_span_days_KS", "rating_mean_per_user_KS",
        "repeat_rate_per_user_KS", "unique_items_per_user_KS",
    ]
    for seed in seeds:
        for metric in primary:
            g1 = per_seed_errors[(seed, "aggregate", metric)]
            g2 = per_seed_errors[(seed, "behavior_aware", metric)]
            win_rows.append({
                "seed": seed, "metric": metric, "g1_error": g1, "g2_error": g2,
                "g2_minus_g1": g2 - g1, "g2_wins": g2 < g1,
            })
    distributions = pd.DataFrame(distribution_rows)
    temporal = pd.DataFrame(temporal_rows)
    ratings = pd.DataFrame(rating_rows)
    privacy = pd.DataFrame(privacy_rows)
    wins = pd.DataFrame(win_rows)
    distributions.to_csv(output / "distribution_distances_by_seed.csv", index=False)
    temporal.to_csv(output / "temporal_metrics_by_seed.csv", index=False)
    ratings.to_csv(output / "rating_by_activity_by_seed.csv", index=False)
    privacy.to_csv(output / "privacy_by_activity_by_seed.csv", index=False)
    wins.to_csv(output / "g2_vs_g1_seed_wins.csv", index=False)
    summary = wins.groupby("metric", as_index=False).agg(
        seeds=("seed", "nunique"), g2_wins=("g2_wins", "sum"),
        g1_error_mean=("g1_error", "mean"), g2_error_mean=("g2_error", "mean"),
        delta_mean=("g2_minus_g1", "mean"), delta_std=("g2_minus_g1", "std"),
    )
    summary["delta_ci95_half_width"] = 1.96 * summary.delta_std / np.sqrt(summary.seeds)
    summary.to_csv(output / "g2_vs_g1_stability_summary.csv", index=False)
    privacy_summary = privacy.groupby(
        ["variant", "activity_stratum", "metric"], as_index=False
    ).agg(
        seeds=("seed", "nunique"), sampled_users_mean=("sampled_users", "mean"),
        mean=("value", "mean"), std=("value", "std"), min=("value", "min"), max=("value", "max"),
    )
    privacy_summary.to_csv(output / "privacy_by_activity_summary.csv", index=False)
    decision = {
        "status": "PASS",
        "scope": "extended_descriptive_generalization_audit",
        "generator_selection_or_tuning_performed": False,
        "test_window_used": False,
        "privacy_nearest_history_is_deterministically_sampled": True,
        "max_privacy_users_per_stratum_seed_variant": max_privacy_users,
        "g2_primary_wins": summary[["metric", "seeds", "g2_wins"]].to_dict("records"),
    }
    (output / "extended_audit_manifest.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    print(json.dumps({"status": "PASS", "output_dir": str(output)}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/prime_pantry_generalization.yaml")
    parser.add_argument("--max-privacy-users", type=int, default=2000)
    args = parser.parse_args()
    main_run(args.config, args.max_privacy_users)


if __name__ == "__main__":
    main()
