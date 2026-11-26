from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MPL_CACHE = ROOT / "results" / ".matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT / "src"))

from synthetic_rec_eval.evaluation.paper_reporting import output_hashes, sha256, write_table  # noqa: E402
from synthetic_rec_eval.evaluation.prime_pantry_paper_reporting import (  # noqa: E402
    DISPLAY_MODEL, DISPLAY_SOURCE, MODELS, PRIMARY_METRICS, SOURCES,
    primary_bootstrap, primary_performance, primary_rank_preservation,
    validation_test_drift, verify_b2c_freeze,
)


COLORS = {"real_training": "#222222", "G1_aggregate": "#4477AA", "G2_behavior_aware": "#EE8833"}
MARKERS = {"real_training": "o", "G1_aggregate": "s", "G2_behavior_aware": "^"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 10, "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 120, "savefig.dpi": 300,
    })


def save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(png, bbox_inches="tight", metadata={"Software": "SyntheticRecEval"})
    fig.savefig(pdf, bbox_inches="tight", metadata={"Creator": "SyntheticRecEval", "CreationDate": None, "ModDate": None})
    plt.close(fig)
    return [png, pdf]


def performance_figure(data: pd.DataFrame, stem: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6), constrained_layout=True)
    x = np.arange(len(MODELS), dtype=float)
    offsets = dict(zip(SOURCES, [-0.18, 0.0, 0.18]))
    for ax, metric in zip(axes, PRIMARY_METRICS):
        for source in SOURCES:
            rows = data[data.source.eq(source)].set_index("model").reindex(MODELS)
            mean = rows[f"{metric}_mean"].to_numpy()
            std = rows[f"{metric}_std"].fillna(0).to_numpy()
            ax.errorbar(x + offsets[source], mean, yerr=std, fmt=MARKERS[source],
                        color=COLORS[source], capsize=2, lw=.8, label=DISPLAY_SOURCE[source])
        ax.set_title(metric.replace("_at_10", "@10").upper())
        ax.set_xticks(x, [DISPLAY_MODEL[model] for model in MODELS], rotation=22, ha="right")
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
    axes[0].legend(frameon=False, ncol=3)
    return save_figure(fig, stem)


def gap_figure(data: pd.DataFrame, stem: Path) -> list[Path]:
    data = data[data.right_source.eq("real_training")]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8), constrained_layout=True)
    y = np.arange(len(MODELS), dtype=float)
    for ax, metric in zip(axes, PRIMARY_METRICS):
        for source, offset in [("G1_aggregate", -.10), ("G2_behavior_aware", .10)]:
            rows = data[(data.metric.eq(metric)) & (data.left_source.eq(source))].set_index("model").reindex(MODELS)
            value = rows.delta_left_minus_right.to_numpy()
            lower, upper = rows.ci95_lower.to_numpy(), rows.ci95_upper.to_numpy()
            ax.errorbar(value, y + offset, xerr=np.vstack([value - lower, upper - value]),
                        fmt=MARKERS[source], color=COLORS[source], capsize=2, lw=1,
                        label=DISPLAY_SOURCE[source])
        ax.axvline(0, color="#555555", ls="--", lw=.8)
        ax.set_title(metric.replace("_at_10", "@10").upper())
        ax.set_yticks(y, [DISPLAY_MODEL[model] for model in MODELS])
        ax.invert_yaxis()
        ax.set_xlabel("Synthetic - Real (95% hierarchical bootstrap CI)")
        ax.grid(axis="x", color="#dddddd", linewidth=.6)
    axes[0].legend(frameon=False)
    return save_figure(fig, stem)


def ranking_figure(rank: pd.DataFrame, stem: Path) -> list[Path]:
    sources = SOURCES[1:]
    ordered = rank.set_index(["metric", "source"]).reindex(
        pd.MultiIndex.from_product([PRIMARY_METRICS, sources])
    ).reset_index()
    values = ordered.spearman_model_rank_correlation.to_numpy().reshape(2, 2)
    fig, ax = plt.subplots(figsize=(4.8, 2.8), constrained_layout=True)
    image = ax.imshow(values, vmin=-1, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(2), [DISPLAY_SOURCE[source] for source in sources])
    ax.set_yticks(range(2), [metric.replace("_at_10", "@10").upper() for metric in PRIMARY_METRICS])
    for row in range(2):
        for column in range(2):
            ax.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center", fontweight="bold")
    ax.set_title("Agreement with real-data model ranking")
    fig.colorbar(image, ax=ax, label="Spearman correlation", shrink=.82)
    return save_figure(fig, stem)


def drift_figure(drift: pd.DataFrame, stem: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(6.4, 3.8), constrained_layout=True)
    x = np.array([0.0, 1.0])
    for row in drift.itertuples(index=False):
        ax.plot(x, [row.validation_ndcg_at_10, row.test_ndcg_at_10], marker="o", lw=1.4,
                label=DISPLAY_MODEL[row.model])
    ax.set_xticks(x, ["Validation", "Test"])
    ax.set_ylabel("Real-data NDCG@10")
    ax.set_title("Temporal drift in real-data model ranking")
    ax.grid(axis="y", color="#dddddd", linewidth=.6)
    ax.legend(frameon=False, ncol=2)
    return save_figure(fig, stem)


def run(base: Path, output_dir: Path) -> None:
    verification = verify_b2c_freeze(base)
    final_dir = base / "final_test"
    analysis_dir = final_dir / "analysis"
    metrics = pd.read_csv(analysis_dir / "final_metrics_by_source.csv")
    rank = pd.read_csv(analysis_dir / "final_rank_preservation.csv")
    bootstrap = pd.read_csv(analysis_dir / "final_hierarchical_bootstrap.csv")
    primary = primary_performance(metrics)
    primary_rank = primary_rank_preservation(rank)
    primary_bs = primary_bootstrap(bootstrap)
    drift = validation_test_drift(base, metrics)
    query = json.loads((final_dir / "test_query_summary.json").read_text(encoding="utf-8"))

    tables, figures = output_dir / "tables", output_dir / "figures"
    generated: list[Path] = []
    generated += write_table(pd.DataFrame([query]), tables / "table_b2c_evaluation_population")
    generated += write_table(primary, tables / "table_b2c_primary_performance")
    generated += write_table(primary_rank, tables / "table_b2c_rank_preservation")
    generated += write_table(primary_bs, tables / "table_b2c_primary_bootstrap_holm")
    generated += write_table(drift, tables / "table_b2c_validation_test_drift")
    secondary = metrics[metrics.task.eq("unseen_only") & metrics.model.isin(MODELS) & metrics.source.isin(SOURCES)].copy()
    generated += write_table(secondary, tables / "table_b2c_secondary_unseen_only")

    style()
    generated += performance_figure(primary, figures / "figure_b2c_1_primary_performance")
    generated += gap_figure(primary_bs, figures / "figure_b2c_2_synthetic_real_gaps")
    generated += ranking_figure(primary_rank, figures / "figure_b2c_3_rank_preservation")
    generated += drift_figure(drift, figures / "figure_b2c_4_validation_test_drift")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "PASS",
        "role": "deterministic_reporting_from_frozen_prime_pantry_results",
        "b2c_final_lock_sha256": sha256(base / "final_lock" / "b2c_final_lock_decision.json"),
        "input_verification": verification,
        "test_recomputed": False,
        "models_refitted": False,
        "queries_rebuilt": False,
        "hyperparameters_selected": False,
        "tables": 6,
        "figures": 4,
        "outputs": output_hashes(generated, output_dir),
    }
    (output_dir / "paper_artifacts_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "PASS", "tables": 6, "figures": 4,
                      "files": len(generated), "output_dir": str(output_dir)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paper artifacts from frozen Prime Pantry results")
    parser.add_argument("--input-dir", default="results/recommenders/prime_pantry/v1")
    parser.add_argument("--output-dir", default="results/paper/prime_pantry")
    args = parser.parse_args()
    run(Path(args.input_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
