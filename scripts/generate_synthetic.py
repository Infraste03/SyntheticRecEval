from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b, load_prime_pantry
from synthetic_rec_eval.evaluation import (
    b2b_fidelity_metrics, basket_any_neighbor_hit_rate, basket_exact_copy_rate,
    basket_exact_copy_rate_by_size,
    basket_neighbor_hit_rate, basket_neighbor_hit_rate_by_size,
    basket_order_mean_neighbor_hit_rate, compare_fidelity,
    fitted_neighbor_topk_macro_recall,
    item_popularity_js, prime_pantry_fidelity_metrics,
    transition_neighbor_hit_rate,
)
from synthetic_rec_eval.generators import B2BGenerator, PrimePantryGenerator
from synthetic_rec_eval.generators.common import file_sha256
from synthetic_rec_eval.generators.structure import (
    fit_basket_neighbors, fit_day_transition_neighbors,
)


def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def _validate_protocol(protocol: dict) -> None:
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    validation_start = pd.to_datetime(protocol["validation_start"], utc=True)
    validation_end = pd.to_datetime(protocol["validation_end"], utc=True)
    test_start = pd.to_datetime(protocol["test_start"], utc=True)
    test_end = pd.to_datetime(protocol["test_end"], utc=True)
    if not train_end < validation_start <= validation_end < test_start <= test_end:
        raise ValueError("Protocol windows must be ordered and non-overlapping")


def _duration(seconds: float) -> str:
    seconds = max(int(round(seconds)), 0)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _progress_bar(done: int, total: int, width: int = 24) -> str:
    fraction = done / total if total else 1.0
    filled = min(int(round(width * fraction)), width)
    return f"[{'#' * filled}{'-' * (width - filled)}] {100 * fraction:5.1f}%"


def _source_manifest(domain: str, dataset_config: dict) -> list[dict]:
    ds = dataset_config["dataset"]
    if domain == "b2b":
        paths = sorted(Path(ds["input_dir"]).glob(ds.get("file_glob", "*.csv")))
    else:
        paths = [Path(ds["input_path"])]
    return [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path)}
        for path in paths
    ]


def run(
    config_path: str, seed_override: int | None = None,
    resume_existing: bool = False,
) -> None:
    run_started = time.perf_counter()
    config = _load_yaml(config_path)
    experiment = config["experiment"]
    protocol = config["protocol"]
    _validate_protocol(protocol)
    dataset_config = _load_yaml(experiment["dataset_config"])
    domain = experiment["domain"]
    print(f"Loading {domain} data from {experiment['dataset_config']} ...", flush=True)
    if domain == "b2b":
        events, load_report = load_b2b(dataset_config)
        metric_function = b2b_fidelity_metrics
    elif domain == "prime_pantry":
        events, load_report = load_prime_pantry(dataset_config)
        metric_function = prime_pantry_fidelity_metrics
    else:
        raise ValueError(f"Unsupported domain: {domain}")
    events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
    train_end = pd.to_datetime(protocol["train_end"], utc=True)
    training = events[events.timestamp <= train_end].copy()
    held_out = events[events.timestamp > train_end].copy()
    if training.empty or held_out.empty:
        raise ValueError("Expected both training and held-out events")
    print(
        f"Loaded {len(events):,} rows: {len(training):,} training, "
        f"{len(held_out):,} held out.", flush=True,
    )
    source_manifest = _source_manifest(domain, dataset_config)
    print("Fitting the real-data relational reference ...", flush=True)
    relation_model = (
        fit_basket_neighbors(
            training,
            min_user_support=config["generator"].get(
                "basket_neighbor_min_user_support", 1
            ),
        ) if domain == "b2b"
        else fit_day_transition_neighbors(training)
    )
    seeds = [seed_override] if seed_override is not None else experiment["seeds"]
    strategies = config["generator"]["strategies"]
    units_per_seed = len(strategies) + 2  # generators, metrics, persisted manifest
    total_units = len(seeds) * units_per_seed
    completed_units = 0

    def report_progress(message: str) -> None:
        elapsed = time.perf_counter() - run_started
        eta = (
            elapsed / completed_units * (total_units - completed_units)
            if completed_units else 0.0
        )
        print(
            f"{_progress_bar(completed_units, total_units)} {message} | "
            f"elapsed {_duration(elapsed)} | ETA {_duration(eta)}",
            flush=True,
        )

    report_progress(f"Reference ready; starting {len(seeds)} seed(s)")
    root_output = Path(experiment["output_dir"])
    root_output.mkdir(parents=True, exist_ok=True)

    for seed_index, seed in enumerate(seeds, start=1):
        seed_started = time.perf_counter()
        print(
            f"\nSeed {seed_index}/{len(seeds)}: {int(seed)}",
            flush=True,
        )
        seed_output = root_output / f"seed_{int(seed):06d}"
        seed_output.mkdir(parents=True, exist_ok=True)
        generated_events: dict[str, pd.DataFrame] = {}
        run_metadata: dict[str, dict] = {}
        prior_manifest_path = seed_output / "manifest.json"
        prior_manifest = (
            json.loads(prior_manifest_path.read_text(encoding="utf-8"))
            if resume_existing and prior_manifest_path.exists() else {}
        )
        for strategy_index, strategy in enumerate(strategies, start=1):
            strategy_started = time.perf_counter()
            print(
                f"  Strategy {strategy_index}/{len(strategies)}: {strategy} ...",
                flush=True,
            )
            parquet_path = seed_output / f"{strategy}.parquet"
            if resume_existing and parquet_path.exists():
                generated_events[strategy] = pd.read_parquet(parquet_path)
                run_metadata[strategy] = prior_manifest.get("generators", {}).get(
                    strategy, {"resumed_existing_artifact": True}
                )
                completed_units += 1
                report_progress(f"Resumed seed {seed} / {strategy}")
                continue
            if domain == "b2b":
                generator = B2BGenerator(
                    strategy=strategy, seed=int(seed),
                    repeat_prior_strength=config["generator"].get("repeat_prior_strength", 5.0),
                    cooccurrence_strength=config["generator"].get("cooccurrence_strength", 0.7),
                    basket_coherence_strength=config["generator"].get(
                        "basket_coherence_strength", 1.5
                    ),
                    repeat_structure_candidate_dates=config["generator"].get(
                        "repeat_structure_candidate_dates", 12
                    ),
                    basket_neighbor_min_user_support=config["generator"].get(
                        "basket_neighbor_min_user_support", 1
                    ),
                    precomputed_basket_neighbors=relation_model,
                )
            else:
                generator = PrimePantryGenerator(
                    strategy=strategy, seed=int(seed),
                    transition_strength=config["generator"].get("transition_strength", 0.7),
                    precomputed_transition_neighbors=relation_model,
                )
            result = generator.fit(training, train_end).generate()
            if result.events.timestamp.max() > train_end:
                raise AssertionError("Generated event after train_end")
            result.events.to_parquet(parquet_path, index=False)
            generated_events[strategy] = result.events
            run_metadata[strategy] = result.metadata
            completed_units += 1
            report_progress(
                f"Finished seed {seed} / {strategy} in "
                f"{_duration(time.perf_counter() - strategy_started)}"
            )

        print("  Computing fidelity and relational metrics ...", flush=True)
        real_metrics = metric_function(training, train_end)
        generated_metrics = {
            strategy: metric_function(frame, train_end)
            for strategy, frame in generated_events.items()
        }
        comparison = compare_fidelity(real_metrics, generated_metrics)
        relation_rows = []
        relation_functions = (
            {
                "basket_neighbor_hit_rate": basket_neighbor_hit_rate,
                "basket_order_mean_neighbor_hit_rate": basket_order_mean_neighbor_hit_rate,
                "basket_any_neighbor_hit_rate": basket_any_neighbor_hit_rate,
            }
            if domain == "b2b"
            else {"transition_neighbor_hit_rate": transition_neighbor_hit_rate}
        )
        for metric_name, relation_function in relation_functions.items():
            real_relation = relation_function(training, relation_model)
            for strategy, frame in generated_events.items():
                value = relation_function(frame, relation_model)
                relation_rows.append({
                    "metric": metric_name,
                    "generator": strategy, "real": real_relation,
                    "synthetic": value, "absolute_error": abs(value - real_relation),
                    "relative_error": abs(value - real_relation) / abs(real_relation)
                    if real_relation else float("nan"),
                })
        if domain == "b2b":
            real_by_size = basket_neighbor_hit_rate_by_size(training, relation_model)
            for strategy, frame in generated_events.items():
                synthetic_by_size = basket_neighbor_hit_rate_by_size(frame, relation_model)
                for size_label, real_value in real_by_size.items():
                    value = synthetic_by_size[size_label]
                    relation_rows.append({
                        "metric": f"basket_neighbor_hit_rate_{size_label}",
                        "generator": strategy, "real": real_value,
                        "synthetic": value, "absolute_error": abs(value - real_value),
                        "relative_error": abs(value - real_value) / abs(real_value)
                        if real_value else float("nan"),
                    })
                topk_recall = fitted_neighbor_topk_macro_recall(relation_model, frame)
                relation_rows.append({
                    "metric": "basket_neighbor_topk_macro_recall",
                    "generator": strategy, "real": 1.0,
                    "synthetic": topk_recall, "absolute_error": 1.0 - topk_recall,
                    "relative_error": 1.0 - topk_recall,
                })
                copy_rate = basket_exact_copy_rate(training, frame)
                relation_rows.append({
                    "metric": "basket_exact_copy_rate",
                    "generator": strategy, "real": 0.0,
                    "synthetic": copy_rate, "absolute_error": copy_rate,
                    "relative_error": float("nan"),
                })
                for size_label, size_copy_rate in basket_exact_copy_rate_by_size(
                    training, frame
                ).items():
                    relation_rows.append({
                        "metric": f"basket_exact_copy_rate_{size_label}",
                        "generator": strategy, "real": 0.0,
                        "synthetic": size_copy_rate,
                        "absolute_error": size_copy_rate,
                        "relative_error": float("nan"),
                    })
        comparison = pd.concat([comparison, pd.DataFrame(relation_rows)], ignore_index=True)
        comparison.to_csv(seed_output / "fidelity_metrics.csv", index=False)
        popularity_reference = (
            training.drop_duplicates(["order_id", "item_id"])
            if domain == "b2b" else training
        )
        popularity = {
            strategy: item_popularity_js(popularity_reference, frame)
            for strategy, frame in generated_events.items()
        }
        completed_units += 1
        report_progress(f"Computed metrics for seed {seed}")
        manifest = {
            "experiment": experiment["name"], "domain": domain, "seed": int(seed),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": str(config_path), "config": config,
            "protocol": protocol, "load_report": load_report,
            "source_files": source_manifest,
            "training_rows": len(training), "held_out_rows_not_used_for_fit": len(held_out),
            "training_analytical_rows": len(popularity_reference),
            "generators": run_metadata, "item_popularity_js": popularity,
            "environment": {
                "python": platform.python_version(), "pandas": pd.__version__,
                "numpy": np.__version__, "platform": platform.platform(),
            },
        }
        (seed_output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8"
        )
        completed_units += 1
        report_progress(
            f"Completed {domain} seed={seed} in "
            f"{_duration(time.perf_counter() - seed_started)}: {seed_output}"
        )
    print(
        f"\nAll {len(seeds)} seed(s) completed in "
        f"{_duration(time.perf_counter() - run_started)}.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit G1/G2 on real training history only")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, help="Run one seed instead of the configured seed list")
    parser.add_argument(
        "--resume", action="store_true",
        help="Reuse existing per-strategy Parquet files and generate only missing artifacts",
    )
    args = parser.parse_args()
    run(args.config, args.seed, args.resume)


if __name__ == "__main__":
    main()

