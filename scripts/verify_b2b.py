from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b, temporal_split
from synthetic_rec_eval.analysis import (
    analyze_b2b, b2b_reference_comparison, behavioral_statistics,
)


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce preregistered B2B statistics")
    parser.add_argument("--config", default="configs/b2b.yaml")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    events, load_report = load_b2b(config)
    split = temporal_split(events, config["split"])
    metrics, cohort, order_items = analyze_b2b(split.history, split.followup)
    verification = b2b_reference_comparison(metrics)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    events.to_parquet(output / "normalized_events.parquet", index=False)
    split.history.to_parquet(output / "history.parquet", index=False)
    split.followup.to_parquet(output / "followup.parquet", index=False)
    cohort.to_csv(output / "user_cohort.csv", index=False)
    order_items.to_parquet(output / "history_order_items.parquet", index=False)
    verification.to_csv(output / "reference_comparison.csv", index=False)
    summary = {
        "load_report": load_report, "metrics": metrics,
        "behavioral_statistics": behavioral_statistics(split.history, config["split"]["history_end"]),
        "window_counts": {"history": len(split.history), "followup": len(split.followup),
                          "outside": len(split.outside)},
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=json_default), encoding="utf-8"
    )
    print(verification.to_string(index=False))
    print(f"\nResults written to {output}")


if __name__ == "__main__":
    main()

