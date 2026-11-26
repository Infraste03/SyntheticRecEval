from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from synthetic_rec_eval.generators.common import file_sha256


MODELS = ["global_popularity", "time_decayed_popularity", "item_knn", "bpr"]
SOURCES = ["real_training", "G1_aggregate", "G2_behavior_aware"]
METRICS = ["ndcg_at_10", "recall_at_10"]
CONTRASTS = [
    ("G1_aggregate", "real_training"),
    ("G2_behavior_aware", "real_training"),
    ("G2_behavior_aware", "G1_aggregate"),
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cube(frame: pd.DataFrame, users: list[str], metric: str):
    generators = sorted(frame.generator_seed.fillna(-1).astype(int).unique())
    model_seeds = sorted(frame.model_seed.fillna(-1).astype(int).unique())
    values = np.empty((len(users), len(generators), len(model_seeds)), dtype=float)
    normalized = frame.assign(
        generator_seed=frame.generator_seed.fillna(-1).astype(int),
        model_seed=frame.model_seed.fillna(-1).astype(int),
    )
    for gi, generator in enumerate(generators):
        part = normalized[normalized.generator_seed == generator]
        pivot = part.pivot(index="query_id", columns="model_seed", values=metric)
        values[:, gi, :] = pivot.reindex(index=users, columns=model_seeds).to_numpy(float)
    if np.isnan(values).any():
        raise RuntimeError("Incomplete final-test query cube")
    return values, generators, model_seeds


def hierarchical_bootstrap(
    query_metrics: pd.DataFrame, seed: int, resamples: int, confidence: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    alpha = (1.0 - confidence) / 2.0
    primary = query_metrics[query_metrics.task == "repeat_allowed"]
    for model in MODELS:
        model_frame = primary[primary.model == model]
        for metric in METRICS:
            for left_source, right_source in CONTRASTS:
                print(
                    f"Bootstrap {model} {metric}: {left_source} - {right_source}",
                    flush=True,
                )
                left = model_frame[model_frame.source == left_source]
                right = model_frame[model_frame.source == right_source]
                users = sorted(set(left.query_id.astype(str)) & set(right.query_id.astype(str)))
                left_cube, left_generators, left_models = cube(left, users, metric)
                right_cube, right_generators, right_models = cube(right, users, metric)
                if left_models != right_models:
                    raise RuntimeError("Model seeds are not paired across sources")
                paired_generators = (
                    left_source != "real_training"
                    and right_source != "real_training"
                )
                if paired_generators and left_generators != right_generators:
                    raise RuntimeError("Generator seeds are not paired")
                deltas = np.empty(resamples, dtype=float)
                for draw in range(resamples):
                    ui = rng.integers(0, len(users), len(users))
                    mi = rng.integers(0, len(left_models), len(left_models))
                    lgi = rng.integers(0, len(left_generators), len(left_generators))
                    rgi = lgi if paired_generators else rng.integers(
                        0, len(right_generators), len(right_generators)
                    )
                    left_mean = float(left_cube[ui][:, lgi][:, :, mi].mean())
                    right_mean = float(right_cube[ui][:, rgi][:, :, mi].mean())
                    deltas[draw] = left_mean - right_mean
                lower, upper = np.quantile(deltas, [alpha, 1.0 - alpha])
                observed_left = float(left_cube.mean())
                observed_right = float(right_cube.mean())
                p_lower = (int((deltas <= 0).sum()) + 1) / (resamples + 1)
                p_upper = (int((deltas >= 0).sum()) + 1) / (resamples + 1)
                rows.append({
                    "model": model,
                    "task": "repeat_allowed",
                    "metric": metric,
                    "left_source": left_source,
                    "right_source": right_source,
                    "queries": len(users),
                    "generator_seeds_left": len(left_generators),
                    "generator_seeds_right": len(right_generators),
                    "model_seeds": len(left_models),
                    "bootstrap_resamples": resamples,
                    "left_mean": observed_left,
                    "right_mean": observed_right,
                    "delta_left_minus_right": observed_left - observed_right,
                    "ci95_lower": float(lower),
                    "ci95_upper": float(upper),
                    "two_sided_p": min(1.0, 2.0 * min(p_lower, p_upper)),
                })
    result = pd.DataFrame(rows)
    result["holm_adjusted_p"] = np.nan
    for _, indexes in result.groupby(["model", "metric"]).groups.items():
        ordered = sorted(indexes, key=lambda index: result.loc[index, "two_sided_p"])
        running = 0.0
        m = len(ordered)
        for rank, index in enumerate(ordered):
            adjusted = min(1.0, (m - rank) * result.loc[index, "two_sided_p"])
            running = max(running, adjusted)
            result.loc[index, "holm_adjusted_p"] = running
    result["holm_significant_0_05"] = result.holm_adjusted_p < 0.05
    return result


def condition_summary(query_metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        query_metrics.groupby(
            ["model", "source", "generator_seed", "model_seed", "task"],
            dropna=False,
        )[["ndcg_at_10", "recall_at_10", "hit_rate_at_10", "map_at_10"]]
        .mean()
        .reset_index()
    )


def rank_preservation(condition: pd.DataFrame) -> pd.DataFrame:
    rows = []
    means = condition.groupby(["source", "task", "model"], dropna=False)[METRICS].mean().reset_index()
    for task in ["repeat_allowed", "unseen_only"]:
        for metric in METRICS:
            real = means[(means.source == "real_training") & (means.task == task)].set_index("model")[metric].reindex(MODELS)
            real_rank = real.rank(ascending=False, method="average")
            for source in ["G1_aggregate", "G2_behavior_aware"]:
                synthetic = means[(means.source == source) & (means.task == task)].set_index("model")[metric].reindex(MODELS)
                synthetic_rank = synthetic.rank(ascending=False, method="average")
                agreements = []
                kendall_products = []
                reversals = []
                tie_disagreements = []
                for i, left in enumerate(MODELS):
                    for right in MODELS[i + 1:]:
                        real_sign = np.sign(real[left] - real[right])
                        synthetic_sign = np.sign(synthetic[left] - synthetic[right])
                        agreements.append(real_sign == synthetic_sign)
                        if real_sign != 0 and synthetic_sign != 0:
                            kendall_products.append(real_sign * synthetic_sign)
                        if real_sign * synthetic_sign < 0:
                            reversals.append(f"{left}|{right}")
                        elif real_sign != synthetic_sign:
                            tie_disagreements.append(f"{left}|{right}")
                rows.append({
                    "source": source,
                    "task": task,
                    "metric": metric,
                    "spearman_model_rank_correlation": float(real_rank.corr(synthetic_rank, method="pearson")),
                    "kendall_model_rank_correlation": float(np.mean(kendall_products)),
                    "real_best_model": str(real.idxmax()),
                    "synthetic_best_model": str(synthetic.idxmax()),
                    "best_model_agreement": bool(real.idxmax() == synthetic.idxmax()),
                    "pairwise_order_agreement": float(np.mean(agreements)),
                    "rank_reversal_count": len(reversals),
                    "rank_reversals": json.dumps(reversals, separators=(",", ":")),
                    "tie_disagreement_count": len(tie_disagreements),
                    "tie_disagreements": json.dumps(tie_disagreements, separators=(",", ":")),
                })
    return pd.DataFrame(rows)


def run(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    final_dir = Path(config["experiment"]["output_dir"])
    manifest_path = final_dir / "final_test_manifest.json"
    query_path = final_dir / "query_metrics.parquet"
    condition_path = final_dir / "condition_metrics.csv"
    manifest = load_json(manifest_path)
    if manifest.get("status") != "PASS" or manifest.get("test_status") != "ANALYZED_ONCE":
        raise RuntimeError("Final test is not a completed one-time execution")
    for path in (query_path, condition_path):
        if file_sha256(path) != manifest["outputs"][path.name]["sha256"]:
            raise RuntimeError(f"Frozen final-test artifact hash mismatch: {path}")
    query_metrics = pd.read_parquet(query_path)
    condition = condition_summary(query_metrics)
    uncertainty = config["primary_analysis"]["uncertainty"]
    bootstrap = hierarchical_bootstrap(
        query_metrics,
        int(uncertainty["seed"]),
        int(uncertainty["resamples"]),
        float(uncertainty["confidence_level"]),
    )
    ranks = rank_preservation(condition)
    source_summary = (
        condition.groupby(["model", "source", "task"], dropna=False)[
            ["ndcg_at_10", "recall_at_10", "hit_rate_at_10", "map_at_10"]
        ].agg(["mean", "std", "min", "max"]).reset_index()
    )
    source_summary.columns = ["_".join(column).rstrip("_") for column in source_summary.columns]

    output = final_dir / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "final_condition_metrics_recomputed.csv": condition,
        "final_metrics_by_source.csv": source_summary,
        "final_hierarchical_bootstrap.csv": bootstrap,
        "final_rank_preservation.csv": ranks,
    }
    for name, frame in paths.items():
        frame.to_csv(output / name, index=False)
    recorded_condition = pd.read_csv(condition_path)
    replay_keys = ["model", "source", "generator_seed", "model_seed", "task"]
    replay = condition.merge(
        recorded_condition,
        on=replay_keys,
        how="outer",
        validate="one_to_one",
        suffixes=("_recomputed", "_recorded"),
        indicator=True,
    )
    metric_columns = ["ndcg_at_10", "recall_at_10", "hit_rate_at_10", "map_at_10"]
    replay_exact = replay._merge.eq("both").all() and all(
        np.allclose(
            replay[f"{metric}_recomputed"],
            replay[f"{metric}_recorded"],
            rtol=0.0,
            atol=1e-15,
        )
        for metric in metric_columns
    )
    checks = pd.DataFrame([
        {"check": "final_manifest_pass", "status": "PASS", "detail": manifest["status"]},
        {"check": "condition_replay_exact", "status": "PASS" if replay_exact else "FAIL", "detail": f"rows={len(condition)}"},
        {"check": "bootstrap_rows", "status": "PASS" if len(bootstrap) == 24 else "FAIL", "detail": f"rows={len(bootstrap)}"},
        {"check": "rank_rows", "status": "PASS" if len(ranks) == 8 else "FAIL", "detail": f"rows={len(ranks)}"},
        {"check": "no_model_selection", "status": "PASS", "detail": "locked outputs only"},
    ])
    checks.to_csv(output / "final_analysis_checks.csv", index=False)
    failures = checks[checks.status != "PASS"]
    analysis_manifest = {
        "status": "PASS" if failures.empty else "FAIL",
        "phase": "B2C_FINAL_TEST_PREDECLARED_ANALYSIS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": file_sha256(config_path),
        "final_test_manifest_sha256": file_sha256(manifest_path),
        "query_metrics_sha256": file_sha256(query_path),
        "condition_metrics_sha256": file_sha256(condition_path),
        "reporting_anomalies": [
            "final_test_checks.csv fold-in failure count detail is negative due to boolean bitwise inversion; PASS predicate used all() and is valid",
            "final_test_manifest.json captured attempt_002 console log while tee was still writing; scientific artifact hashes are unaffected",
        ],
        "test_status": "ANALYZED_ONCE_NO_REFIT_NO_RESELECTION",
        "failed_checks": failures.check.tolist(),
        "outputs": {},
    }
    for name in [*paths, "final_analysis_checks.csv"]:
        path = output / name
        analysis_manifest["outputs"][name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    (output / "final_analysis_manifest.json").write_text(json.dumps(analysis_manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": analysis_manifest["status"],
        "bootstrap_rows": len(bootstrap),
        "rank_rows": len(ranks),
        "failed_checks": analysis_manifest["failed_checks"],
        "test_status": analysis_manifest["test_status"],
    }, indent=2))
    if not failures.empty:
        raise RuntimeError(f"Final analysis checks failed: {failures.check.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/prime_pantry_final_test_protocol.yaml"))
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
