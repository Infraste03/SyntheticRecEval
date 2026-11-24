from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b
from synthetic_rec_eval.evaluation.recommender_protocol import build_validation_protocol
from synthetic_rec_eval.generators.common import file_sha256


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def run(config_path: str) -> None:
    config_file = Path(config_path)
    config = load_yaml(config_file)
    experiment, protocol = config["experiment"], config["protocol"]
    if experiment.get("test_status") != "sealed":
        raise RuntimeError("R0 requires test_status: sealed")
    release_config = load_yaml(experiment["release_config"])
    if release_config["protocol"] != {
        key: protocol[key] for key in release_config["protocol"]
    }:
        raise ValueError("R0 protocol differs from the frozen Phase-D release")
    dataset_config = load_yaml(experiment["dataset_config"])
    print("Loading B2B source data ...", flush=True)
    events, load_report = load_b2b(dataset_config)
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)

    # Enforce the sealed-test boundary before passing data to any analytical code.
    development = events.loc[events.timestamp <= validation_end].copy()
    del events
    print(
        f"Building R0 from {len(development):,} development rows; test remains sealed ...",
        flush=True,
    )
    result = build_validation_protocol(development, protocol)
    output = Path(experiment["output_dir"]) / "r0"
    output.mkdir(parents=True, exist_ok=True)
    result.catalog.to_parquet(output / "training_catalog.parquet", index=False)
    result.cohorts.to_parquet(output / "training_user_cohorts.parquet", index=False)
    result.queries.to_parquet(output / "validation_queries.parquet", index=False)
    result.checks.to_csv(output / "r0_checks.csv", index=False)
    pd.DataFrame(result.summary["cohorts"]).to_csv(
        output / "cohort_summary.csv", index=False
    )
    (output / "r0_summary.json").write_text(
        json.dumps(result.summary, indent=2, default=json_default), encoding="utf-8"
    )
    manifest = {
        "status": "PASS",
        "phase": "R0_validation_only",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_file),
        "config_sha256": file_sha256(config_file),
        "release_config_path": experiment["release_config"],
        "release_config_sha256": file_sha256(Path(experiment["release_config"])),
        "protocol": protocol,
        "load_report": load_report,
        "development_max_timestamp": str(development.timestamp.max()),
        "test_events_materialized": False,
        "test_queries_built": False,
        "test_metrics_computed": False,
        "outputs": {
            path.name: {"sha256": file_sha256(path), "bytes": path.stat().st_size}
            for path in sorted(output.iterdir()) if path.is_file()
        },
    }
    manifest_path = output / "r0_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=json_default), encoding="utf-8"
    )
    print(json.dumps({
        "status": "PASS", "output_dir": str(output),
        "validation_queries": result.summary["validation_queries"],
        "validation_evaluable_users": result.summary["validation_evaluable_users"],
        "target_catalog_coverage": result.summary["validation_target_catalog_coverage"],
        "test_status": result.summary["test_status"],
    }, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build leakage-safe B2B recommender validation queries (R0)."
    )
    parser.add_argument(
        "--config", default="configs/experiments/b2b_recommender_protocol.yaml"
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
