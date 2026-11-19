from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_prime_pantry, temporal_split
from synthetic_rec_eval.analysis import (
    analyze_prime_pantry, prime_pantry_reference_comparison,
)
from synthetic_rec_eval.analysis.prime_pantry import deduplicate_interactions


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Prime Pantry B2C statistics")
    parser.add_argument("--config", default="configs/prime_pantry.yaml")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config["dataset"].get("deduplicate", False):
        raise ValueError("Main verification requires deduplicate: false; sensitivity is computed separately")
    events, load_report = load_prime_pantry(config)
    split = temporal_split(events, config["split"])
    metrics, raw_cohort, dedup_cohort, ratings, dedup_report = analyze_prime_pantry(
        events, split.history, split.followup
    )
    verification = prime_pantry_reference_comparison(metrics)
    deduplicated, _ = deduplicate_interactions(events)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    events.to_parquet(output / "normalized_reviews_raw.parquet", index=False)
    deduplicated.to_parquet(output / "normalized_reviews_deduplicated.parquet", index=False)
    raw_cohort.to_csv(output / "user_cohort_raw.csv", index=False)
    dedup_cohort.to_csv(output / "user_cohort_deduplicated.csv", index=False)
    ratings.to_csv(output / "rating_distribution.csv", index=False)
    verification.to_csv(output / "reference_comparison.csv", index=False)
    group_rows = []
    for representation in ("raw", "deduplicated"):
        for n in range(1, 6):
            group_rows.append({
                "representation": representation,
                "history_reviews": n,
                "eligible_users": metrics[f"{representation}_reviews_{n}_users"],
                "returners": metrics[f"{representation}_reviews_{n}_returners"],
                "return_rate_percent": metrics[f"{representation}_reviews_{n}_return_rate"],
            })
    pd.DataFrame(group_rows).to_csv(output / "history_group_comparison.csv", index=False)
    threshold_rows = []
    for threshold in (None, 3, 4, 5):
        history = split.history if threshold is None else split.history[split.history.rating >= threshold]
        followup = split.followup if threshold is None else split.followup[split.followup.rating >= threshold]
        history_users = set(history.user_id.unique())
        followup_users = set(followup.user_id.unique())
        threshold_rows.append({
            "minimum_rating": "all" if threshold is None else threshold,
            "history_events": len(history), "followup_events": len(followup),
            "history_users": len(history_users), "followup_users": len(followup_users),
            "history_users_with_followup_target": len(history_users & followup_users),
        })
    pd.DataFrame(threshold_rows).to_csv(output / "rating_threshold_sensitivity.csv", index=False)
    summary = {
        "load_report": load_report,
        "deduplication_report": dedup_report,
        "metrics": metrics,
        "window_counts": {
            "history": len(split.history), "followup": len(split.followup),
            "outside": len(split.outside),
        },
        "important_interpretation": (
            "Rows are reviews, not observed orders or purchases. Later reviews measure observed "
            "return to reviewing, not customer repurchase."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=json_default), encoding="utf-8"
    )
    print(verification.to_string(index=False))
    print(f"\nResults written to {output}")


if __name__ == "__main__":
    main()

