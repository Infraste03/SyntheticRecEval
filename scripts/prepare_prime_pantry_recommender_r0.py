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

from synthetic_rec_eval.data import load_prime_pantry
from synthetic_rec_eval.evaluation.prime_pantry_recommender_protocol import (
    build_prime_pantry_validation_protocol,
)
from synthetic_rec_eval.generators.common import file_sha256


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def run(config_path: str | Path) -> None:
    config_file = Path(config_path)
    config = load_yaml(config_file)
    experiment, protocol = config["experiment"], config["protocol"]
    if experiment.get("test_status") != "sealed":
        raise RuntimeError("Prime Pantry R0 requires test_status: sealed")

    generalization = load_yaml(experiment["generalization_config"])
    registered_protocol = generalization["protocol"]
    if registered_protocol != {
        key: protocol[key] for key in registered_protocol
    }:
        raise ValueError("R0 temporal protocol differs from the B2C generalization release")
    if generalization["consolidation"]["primary_preprocessing"] != "raw":
        raise ValueError("The consolidated primary preprocessing is not raw")
    if generalization["consolidation"]["positive_interaction_definition"] != (
        "deferred_to_recommender_protocol"
    ):
        raise ValueError("The release did not defer the positive-interaction definition")

    release_decision = load_json(experiment["release_decision"])
    if release_decision.get("status") != "PASS":
        raise RuntimeError("Prime Pantry generalization release is not PASS")
    if release_decision.get("test_used_for_generator_fit_or_selection") is not False:
        raise RuntimeError("Upstream release does not prove test exclusion")
    if release_decision.get("official_variants") != {
        "G1": "aggregate", "G2": "behavior_aware"
    }:
        raise RuntimeError("Upstream official B2C variants changed")

    dataset_config = load_yaml(experiment["dataset_config"])
    if dataset_config["dataset"].get("deduplicate") is not False:
        raise ValueError("Primary B2C R0 requires raw, non-deduplicated reviews")
    if dataset_config["dataset"].get("positive_rating_threshold") is not None:
        raise ValueError("Dataset loader must not silently select the positive threshold")

    print("Loading raw Prime Pantry reviews ...", flush=True)
    events, load_report = load_prime_pantry(dataset_config)
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)

    # The full source file is the immutable raw input and is read by the loader.
    # Drop the sealed window immediately; only this development frame crosses
    # the analytical API. The manifest records this boundary without claiming
    # that test rows were never present at ingestion.
    development = events.loc[events.timestamp <= validation_end].copy()
    del events
    print(
        f"Building B2C R0 from {len(development):,} development rows; "
        "test remains sealed ...",
        flush=True,
    )
    result = build_prime_pantry_validation_protocol(development, protocol)

    output = Path(experiment["output_dir"]) / "r0"
    output.mkdir(parents=True, exist_ok=True)
    result.catalog.to_parquet(output / "training_positive_catalog.parquet", index=False)
    result.cohorts.to_parquet(output / "training_positive_user_cohorts.parquet", index=False)
    result.queries.to_parquet(output / "validation_queries.parquet", index=False)
    result.checks.to_csv(output / "r0_checks.csv", index=False)
    pd.DataFrame(result.summary["cohorts"]).to_csv(
        output / "cohort_summary.csv", index=False
    )
    (output / "r0_summary.json").write_text(
        json.dumps(result.summary, indent=2, default=json_default), encoding="utf-8"
    )
    if (result.checks.status != "PASS").any():
        raise RuntimeError("B2C R0 contains failed checks; manifest will not be written")

    manifest = {
        "status": "PASS",
        "phase": "B2C_R0_VALIDATION_ONLY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_file),
        "config_sha256": file_sha256(config_file),
        "generalization_config_path": experiment["generalization_config"],
        "generalization_config_sha256": file_sha256(
            Path(experiment["generalization_config"])
        ),
        "release_decision_path": experiment["release_decision"],
        "release_decision_sha256": file_sha256(Path(experiment["release_decision"])),
        "dataset_config_path": experiment["dataset_config"],
        "dataset_config_sha256": file_sha256(Path(experiment["dataset_config"])),
        "protocol": protocol,
        "raw_load_report": load_report,
        "development_max_timestamp": str(development.timestamp.max()),
        "raw_source_loaded_as_single_file": True,
        "test_window_available_at_ingestion_boundary": True,
        "test_events_passed_to_analytical_code": False,
        "test_queries_built": False,
        "test_metrics_computed": False,
        "test_status": result.summary["test_status"],
        "outputs": {
            path.name: {"sha256": file_sha256(path), "bytes": path.stat().st_size}
            for path in sorted(output.iterdir())
            if path.is_file() and path.name != "r0_manifest.json"
        },
    }
    (output / "r0_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=json_default), encoding="utf-8"
    )
    print(json.dumps({
        "status": "PASS",
        "output_dir": str(output),
        "positive_rating_threshold": result.summary["positive_rating_threshold"],
        "validation_queries": result.summary["validation_queries"],
        "validation_evaluable_users": result.summary["validation_evaluable_users"],
        "target_catalog_coverage": result.summary["validation_target_catalog_coverage"],
        "test_status": result.summary["test_status"],
    }, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build leakage-safe Prime Pantry validation queries (B2C-R0)."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/prime_pantry_recommender_protocol.yaml",
    )
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
