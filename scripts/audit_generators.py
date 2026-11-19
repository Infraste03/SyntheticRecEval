from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.data import load_b2b, load_prime_pantry


STRATEGIES = ("aggregate", "behavior_aware", "structure_aware")


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def add(rows: list[dict], domain: str, check: str, status: str, detail: str) -> None:
    rows.append({"domain": domain, "check": check, "status": status, "detail": detail})


def audit_domain(config_path: Path, rows: list[dict]) -> None:
    config = load_yaml(config_path)
    experiment = config["experiment"]
    domain = experiment["domain"]
    dataset_config = load_yaml(ROOT / experiment["dataset_config"])
    output = ROOT / experiment["output_dir"]
    expected_seeds = [int(seed) for seed in experiment["seeds"]]
    train_end = pd.to_datetime(config["protocol"]["train_end"], utc=True)

    if domain == "b2b":
        real, _ = load_b2b(dataset_config)
    else:
        real, _ = load_prime_pantry(dataset_config)
    real["timestamp"] = pd.to_datetime(real.timestamp, utc=True)
    training = real[real.timestamp <= train_end].copy()
    held_out = real[real.timestamp > train_end]
    if domain == "b2b":
        analytical = training.drop_duplicates(["order_id", "item_id"])
        expected = {
            "users": analytical.user_id.nunique(), "items": analytical.item_id.nunique(),
            "orders": analytical.order_id.nunique(), "rows": len(analytical),
        }
    else:
        expected = {
            "users": training.user_id.nunique(), "items": training.item_id.nunique(),
            "rows": len(training),
        }
        expected_ratings = training.rating.value_counts().sort_index()
    add(rows, domain, "held_out_not_empty", "PASS" if len(held_out) else "FAIL",
        f"training={len(training)}, held_out={len(held_out)}")

    missing = []
    source_hash_sets = set()
    for seed in expected_seeds:
        seed_dir = output / f"seed_{seed:06d}"
        required = [seed_dir / f"{strategy}.parquet" for strategy in STRATEGIES]
        required += [seed_dir / "fidelity_metrics.csv", seed_dir / "manifest.json"]
        missing.extend(str(path.relative_to(ROOT)) for path in required if not path.exists())
        if missing and any(not path.exists() for path in required):
            continue
        manifest = json.loads((seed_dir / "manifest.json").read_text(encoding="utf-8"))
        source_hash_sets.add(tuple((item["path"], item["sha256"]) for item in manifest["source_files"]))
        if manifest["held_out_rows_not_used_for_fit"] != len(held_out):
            add(rows, domain, f"seed_{seed}_manifest_held_out", "FAIL",
                f"manifest={manifest['held_out_rows_not_used_for_fit']}, expected={len(held_out)}")
        for strategy in STRATEGIES:
            path = seed_dir / f"{strategy}.parquet"
            columns = ["user_id", "item_id", "timestamp", "event_id", "order_id", "basket_id", "rating"]
            frame = pd.read_parquet(path, columns=columns)
            frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
            problems = []
            if frame.timestamp.max() > train_end:
                problems.append("event after train_end")
            if frame[["user_id", "item_id", "timestamp", "event_id"]].isna().any().any():
                problems.append("null required field")
            if not frame.user_id.astype(str).str.startswith("syn_user_").all():
                problems.append("non-synthetic user identifier")
            if frame.event_id.duplicated().any():
                problems.append("duplicate event_id")
            actual = {
                "users": frame.user_id.nunique(), "items": frame.item_id.nunique(),
                "rows": len(frame),
            }
            if domain == "b2b":
                actual["orders"] = frame.order_id.nunique()
                if frame.duplicated(["order_id", "item_id"]).any():
                    problems.append("duplicate order-item pair")
                order_checks = frame.groupby("order_id").agg(
                    users=("user_id", "nunique"), dates=("timestamp", "nunique")
                )
                if not (order_checks.users.eq(1).all() and order_checks.dates.eq(1).all()):
                    problems.append("order crosses user or timestamp")
            else:
                if frame.order_id.notna().any() or frame.basket_id.notna().any():
                    problems.append("review represented as order/basket")
                actual_ratings = frame.rating.value_counts().sort_index()
                if not actual_ratings.equals(expected_ratings):
                    problems.append("rating marginal changed")
            for key, value in expected.items():
                if actual[key] != value:
                    problems.append(f"{key}={actual[key]} expected={value}")
            add(rows, domain, f"seed_{seed}_{strategy}_artifact",
                "FAIL" if problems else "PASS", "; ".join(problems) or str(actual))

    add(rows, domain, "all_registered_artifacts", "FAIL" if missing else "PASS",
        "; ".join(missing) if missing else f"{len(expected_seeds)} seeds x 3 strategies complete")
    add(rows, domain, "source_hashes_consistent", "PASS" if len(source_hash_sets) == 1 else "FAIL",
        f"distinct source manifests={len(source_hash_sets)}")

    summary_path = output / "fidelity_across_seeds.csv"
    if not summary_path.exists():
        add(rows, domain, "across_seed_summary", "FAIL", "missing fidelity_across_seeds.csv")
        return
    summary = pd.read_csv(summary_path)
    generators = set(summary.generator)
    correct_n = summary.n_seeds.eq(len(expected_seeds)).all()
    add(rows, domain, "across_seed_summary", "PASS" if generators == set(STRATEGIES) and correct_n else "FAIL",
        f"generators={sorted(generators)}, n_seeds={sorted(summary.n_seeds.unique())}")

    def error(metric: str, strategy: str) -> float:
        row = summary[(summary.metric == metric) & (summary.generator == strategy)]
        return float(row.absolute_error_mean.iloc[0])

    if domain == "b2b":
        behavioral_metrics = ["mean_user_repeat_rate", "activity_recency_spearman"]
        relation_metric = "basket_neighbor_hit_rate"
        interval_g1 = error("median_repeat_interval_days", "aggregate")
        interval_g2 = error("median_repeat_interval_days", "behavior_aware")
        add(rows, domain, "repeat_interval_known_limitation", "WARNING",
            f"G1 error={interval_g1:.3f}, G2 error={interval_g2:.3f}; behavior-aware is worse")
    else:
        behavioral_metrics = [
            "recency_mean_days", "mean_user_rating_std",
            "users_multiple_events_same_day", "activity_recency_spearman",
        ]
        relation_metric = "transition_neighbor_hit_rate"
    behavior_pass = all(
        error(metric, "behavior_aware") < error(metric, "aggregate")
        for metric in behavioral_metrics
    )
    add(rows, domain, "G2_behavioral_ablation", "PASS" if behavior_pass else "FAIL",
        ", ".join(
            f"{metric}: G1={error(metric, 'aggregate'):.6g}, G2={error(metric, 'behavior_aware'):.6g}"
            for metric in behavioral_metrics
        ))
    relation_pass = error(relation_metric, "structure_aware") < error(
        relation_metric, "behavior_aware"
    )
    add(rows, domain, "G3_relational_ablation", "PASS" if relation_pass else "FAIL",
        f"{relation_metric}: G2 error={error(relation_metric, 'behavior_aware'):.6g}, "
        f"G3 error={error(relation_metric, 'structure_aware'):.6g}")
    add(rows, domain, "privacy_claim", "WARNING",
        "No privacy mechanism or privacy evaluation; outputs must not be described as privacy-preserving")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publication-oriented audit of G1/G2/G3 artifacts")
    parser.add_argument("--output-dir", default="results/generator_audit")
    args = parser.parse_args()
    rows: list[dict] = []
    for config in (
        ROOT / "configs/experiments/b2b_generators.yaml",
        ROOT / "configs/experiments/prime_pantry_generators.yaml",
    ):
        audit_domain(config, rows)
    report = pd.DataFrame(rows)
    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    report.to_csv(output / "generator_audit.csv", index=False)
    failures = report[report.status == "FAIL"]
    warnings = report[report.status == "WARNING"]
    summary = {
        "status": "FAIL" if len(failures) else "PASS_WITH_WARNINGS" if len(warnings) else "PASS",
        "checks": len(report), "passes": int((report.status == "PASS").sum()),
        "warnings": len(warnings), "failures": len(failures),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if len(warnings):
        print("\nWARNINGS")
        print(warnings[["domain", "check", "detail"]].to_string(index=False))
    if len(failures):
        print("\nFAILURES")
        print(failures[["domain", "check", "detail"]].to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()

