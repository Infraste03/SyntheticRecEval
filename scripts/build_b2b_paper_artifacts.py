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

from synthetic_rec_eval.evaluation.paper_reporting import (  # noqa: E402
    DISPLAY_METRIC, DISPLAY_MODEL, METRICS, PRIMARY_MODELS, SOURCES,
    output_hashes, paper_contrast_table, paper_metric_table, primary_contrasts,
    primary_metrics, secondary_metrics, sha256, verify_checksum_register, write_table,
)

COLORS = {"Real": "#222222", "G1": "#4477AA", "G2": "#EE8833", "G3-U2S": "#228833"}
MARKERS = {"Real": "o", "G1": "s", "G2": "^", "G3-U2S": "D"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 10, "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 120, "savefig.dpi": 300,
    })


def save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    fig.savefig(png, bbox_inches="tight", metadata={"Software": "SyntheticRecEval"})
    fig.savefig(pdf, bbox_inches="tight", metadata={"Creator": "SyntheticRecEval", "CreationDate": None, "ModDate": None})
    plt.close(fig)
    return [png, pdf]


def performance_figure(primary: pd.DataFrame, stem: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65), constrained_layout=True)
    x = np.arange(len(PRIMARY_MODELS), dtype=float)
    offsets = dict(zip(SOURCES, [-0.27, -0.09, 0.09, 0.27]))
    for ax, metric in zip(axes, METRICS):
        data = primary[primary.metric.eq(metric)]
        for source in SOURCES:
            rows = data[data.source.eq(source)].set_index("model").reindex(PRIMARY_MODELS)
            ax.scatter(x + offsets[source], rows["mean"], s=35, marker=MARKERS[source], color=COLORS[source], label=source, zorder=3)
            synthetic = source != "Real"
            if synthetic:
                ax.errorbar(x + offsets[source], rows["mean"], yerr=rows["condition_std"], fmt="none", ecolor=COLORS[source], alpha=.65, capsize=2, lw=.8)
        ax.set_title(DISPLAY_METRIC[metric])
        ax.set_xticks(x, [DISPLAY_MODEL[m] for m in PRIMARY_MODELS], rotation=25, ha="right")
        ax.set_ylabel(DISPLAY_METRIC[metric])
        ax.grid(axis="y", color="#dddddd", linewidth=.6, zorder=0)
    axes[0].legend(frameon=False, ncol=4, loc="upper left")
    return save_figure(fig, stem)


def gap_figure(contrasts: pd.DataFrame, stem: Path) -> list[Path]:
    data = contrasts[contrasts.right_source.eq("Real")].copy()
    sources = ["G1", "G2", "G3-U2S"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    y = np.arange(len(PRIMARY_MODELS), dtype=float)
    offsets = {"G1": -0.18, "G2": 0.0, "G3-U2S": 0.18}
    for ax, metric in zip(axes, METRICS):
        subset = data[data.metric.eq(metric)]
        for source in sources:
            rows = subset[subset.left_source.eq(source)].set_index("model").reindex(PRIMARY_MODELS)
            values = rows.delta_left_minus_right.to_numpy()
            lower = rows.ci95_lower.to_numpy()
            upper = rows.ci95_upper.to_numpy()
            ax.errorbar(values, y + offsets[source], xerr=np.vstack([values - lower, upper - values]), fmt=MARKERS[source], color=COLORS[source], capsize=2, lw=1, label=source)
        ax.axvline(0, color="#555555", lw=.8, ls="--")
        ax.set_title(DISPLAY_METRIC[metric])
        ax.set_xlabel("Synthetic − Real (95% hierarchical bootstrap CI)")
        ax.set_yticks(y, [DISPLAY_MODEL[m] for m in PRIMARY_MODELS])
        ax.invert_yaxis()
        ax.grid(axis="x", color="#dddddd", linewidth=.6)
    axes[0].legend(frameon=False, ncol=3, loc="lower right")
    return save_figure(fig, stem)


def ranking_figure(rank: pd.DataFrame, stem: Path) -> list[Path]:
    ordered = rank.set_index(["metric", "source"]).reindex(pd.MultiIndex.from_product([METRICS, ["G1", "G2", "G3-U2S"]])).reset_index()
    values = ordered.spearman.to_numpy().reshape(2, 3)
    fig, ax = plt.subplots(figsize=(5.4, 2.7), constrained_layout=True)
    image = ax.imshow(values, vmin=-1, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(3), ["G1", "G2", "G3-U2S"])
    ax.set_yticks(range(2), [DISPLAY_METRIC[m] for m in METRICS])
    for row in range(2):
        for column in range(3):
            ax.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center", fontweight="bold")
    ax.set_title("Agreement with real-data model ranking (Spearman)")
    fig.colorbar(image, ax=ax, label="Spearman correlation", shrink=.82)
    return save_figure(fig, stem)


def privacy_structure_figure(tradeoff: pd.DataFrame, stem: Path) -> list[Path]:
    privacy = tradeoff[tradeoff.dimension.eq("phase_c_privacy")].copy()
    structure = tradeoff[tradeoff.dimension.eq("phase_b_structure")].copy()
    if privacy.empty or structure.empty:
        raise RuntimeError("Privacy/structure freeze table lacks required dimensions")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    p_labels = [value.replace("_auc", "").replace("_", " ") for value in privacy.metric]
    y = np.arange(len(privacy))
    axes[0].scatter(privacy.baseline_mean, y - .08, color="#AA3377", marker="o", label="G3-U2")
    axes[0].scatter(privacy.candidate_mean, y + .08, color=COLORS["G3-U2S"], marker="D", label="G3-U2S")
    for i, row in privacy.reset_index(drop=True).iterrows():
        axes[0].plot([row.baseline_mean, row.candidate_mean], [i - .08, i + .08], color="#999999", lw=.8)
    axes[0].axvline(.5, color="#555555", ls="--", lw=.8)
    axes[0].set_yticks(y, p_labels)
    axes[0].set_xlabel("Membership-inference AUC (lower is better)")
    axes[0].set_title("Privacy-risk indicators, users with 1–5 orders")
    axes[0].legend(frameon=False)
    s_labels = [value.replace("basket_", "").replace("_", " ") for value in structure.metric]
    sy = np.arange(len(structure))
    delta = structure.candidate_minus_baseline.to_numpy()
    axes[1].barh(sy, delta, color=np.where(delta >= 0, COLORS["G3-U2S"], "#CC6677"))
    axes[1].axvline(0, color="#555555", lw=.8)
    axes[1].set_yticks(sy, s_labels)
    axes[1].set_xlabel("G3-U2S − G3-U2")
    axes[1].set_title("Change in relational fidelity")
    axes[1].ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
    return save_figure(fig, stem)


def run(input_dir: Path, output_dir: Path, tradeoff_path: Path) -> None:
    checksum_register = input_dir / "artifact_checksums_sha256.csv"
    verification = verify_checksum_register(input_dir, checksum_register)
    manifest = json.loads((input_dir / "final_test_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS" or manifest.get("completed_conditions") != manifest.get("planned_conditions"):
        raise RuntimeError("Final-test manifest is not a complete PASS")
    checks = pd.read_csv(input_dir / "final_test_checks.csv")
    if not checks.status.eq("PASS").all():
        raise RuntimeError("At least one final-test check did not pass")
    summary = pd.read_csv(input_dir / "final_metrics_summary.csv")
    bootstrap = pd.read_csv(input_dir / "final_hierarchical_bootstrap.csv")
    ranking = pd.read_csv(input_dir / "final_model_ranking_agreement.csv")
    tradeoff = pd.read_csv(tradeoff_path)
    primary = primary_metrics(summary)
    contrasts = primary_contrasts(bootstrap)
    secondary = secondary_metrics(summary)
    tables = output_dir / "tables"
    figures = output_dir / "figures"
    generated: list[Path] = []
    generated += write_table(paper_metric_table(primary), tables / "table_primary_performance")
    generated += write_table(paper_contrast_table(contrasts), tables / "table_primary_contrasts_holm")
    generated += write_table(ranking, tables / "table_model_ranking_agreement")
    generated += write_table(secondary, tables / "table_secondary_unseen_and_short_history")
    generated += write_table(tradeoff, tables / "table_privacy_structure_tradeoff")
    query = json.loads((input_dir / "final_query_summary.json").read_text(encoding="utf-8"))
    query_table = pd.DataFrame([query])
    generated += write_table(query_table, tables / "table_evaluation_cohort")
    style()
    generated += performance_figure(primary, figures / "figure_1_primary_performance")
    generated += gap_figure(contrasts, figures / "figure_2_synthetic_real_gaps")
    generated += ranking_figure(ranking, figures / "figure_3_ranking_agreement")
    generated += privacy_structure_figure(tradeoff, figures / "figure_4_privacy_structure_tradeoff")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_manifest = {
        "status": "PASS",
        "role": "deterministic_reporting_from_frozen_results",
        "frozen_final_test_manifest_sha256": sha256(input_dir / "final_test_manifest.json"),
        "frozen_checksum_register_sha256": sha256(checksum_register),
        "privacy_structure_input": tradeoff_path.as_posix(),
        "privacy_structure_input_sha256": sha256(tradeoff_path),
        "input_verification": verification,
        "test_recomputed": False,
        "models_refitted": False,
        "outputs": output_hashes(generated, output_dir),
    }
    manifest_path = output_dir / "paper_artifacts_manifest.json"
    manifest_path.write_text(json.dumps(report_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "tables": 6, "figures": 4, "files": len(generated), "output_dir": str(output_dir)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build publication artifacts from frozen B2B results")
    parser.add_argument("--input-dir", default="results/recommenders/b2b/v1/final_test")
    parser.add_argument("--output-dir", default="results/paper/b2b")
    parser.add_argument("--privacy-tradeoff", default="results/phase_c_freeze/b2b/final/privacy_utility_tradeoff.csv")
    args = parser.parse_args()
    run(Path(args.input_dir), Path(args.output_dir), Path(args.privacy_tradeoff))


if __name__ == "__main__":
    main()
