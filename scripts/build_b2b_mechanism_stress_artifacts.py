from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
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

from synthetic_rec_eval.evaluation.mechanism_reporting import (
    DISPLAY_MECHANISM, DISPLAY_METRIC, DISPLAY_MODEL, MECHANISMS, METRICS, MODELS,
    cohort_descriptives, itemknn_overall, itemknn_seed_effects,
    publication_effects, significant_rows, validate_factorial, verify_summary,
)
from synthetic_rec_eval.evaluation.paper_reporting import (
    output_hashes, sha256, write_table,
)


INPUT_FILES = [
    "manifest.json", "transformation_audits.csv", "validation_metrics_summary.csv",
    "paired_hierarchical_bootstrap.csv", "validation_metrics_per_user.parquet",
]


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 10, "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "savefig.dpi": 300,
    })


def save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    fig.savefig(paths[0], bbox_inches="tight", metadata={"Software": "SyntheticRecEval"})
    fig.savefig(paths[1], bbox_inches="tight", metadata={
        "Creator": "SyntheticRecEval", "CreationDate": None, "ModDate": None,
    })
    plt.close(fig)
    return paths


def paired_itemknn_figure(paired: pd.DataFrame, stem: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), constrained_layout=True)
    x = np.array([0, 1])
    for axis, metric in zip(axes, ("Recall@10", "NDCG@10")):
        control = paired[f"{metric} control"].to_numpy()
        rewired = paired[f"{metric} rewired"].to_numpy()
        for seed, left, right in zip(paired["Generator seed"], control, rewired):
            axis.plot(x, [left, right], color="#777777", alpha=.55, lw=.9)
            axis.scatter(x, [left, right], color=["#4477AA", "#CC6677"], s=24, zorder=3)
        axis.plot(x, [control.mean(), rewired.mean()], color="#111111", lw=2.4,
                  marker="o", markersize=5, label="Mean")
        axis.set_xticks(x, ["G3-U2S control", "Basket rewiring"])
        axis.set_ylabel(metric)
        axis.set_title(f"Basket Item-kNN: {metric}")
        axis.grid(axis="y", color="#dddddd", lw=.6)
    axes[0].legend(frameon=False)
    return save_figure(fig, stem)


def effect_heatmap(inference: pd.DataFrame, stem: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), constrained_layout=True)
    index = pd.MultiIndex.from_product([MODELS, MECHANISMS], names=["model", "mechanism"])
    limit = float(inference.delta_stress_minus_control.abs().max())
    for axis, metric in zip(axes, METRICS):
        rows = inference[inference.metric == metric].set_index(["model", "mechanism"]).reindex(index)
        matrix = rows.delta_stress_minus_control.to_numpy().reshape(len(MODELS), len(MECHANISMS))
        q_values = rows.fdr_q_value.to_numpy().reshape(len(MODELS), len(MECHANISMS))
        image = axis.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
        axis.set_xticks(range(len(MECHANISMS)), [DISPLAY_MECHANISM[m].replace(" ", "\n", 1) for m in MECHANISMS])
        axis.set_yticks(range(len(MODELS)), [DISPLAY_MODEL[m] for m in MODELS])
        axis.set_title(DISPLAY_METRIC[metric])
        for row in range(len(MODELS)):
            for column in range(len(MECHANISMS)):
                value = matrix[row, column]
                marker = "*" if q_values[row, column] < .05 else ""
                axis.text(column, row, f"{value:+.3f}{marker}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(image, ax=axes, label="Perturbation - control")
    fig.suptitle("Mechanism stress effects on real-validation utility (* FDR q < 0.05)")
    return save_figure(fig, stem)


def run(input_dir: Path, output_dir: Path, config_path: Path,
        docs_assets: Path | None) -> None:
    manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS" or manifest.get("test_data_used") is not False:
        raise RuntimeError("Mechanism stress manifest is not a validation-only PASS")
    if manifest.get("final_test_outputs_used") is not False:
        raise RuntimeError("Mechanism stress reporting cannot consume final-test outputs")
    if sha256(config_path) != manifest.get("config_sha256"):
        raise RuntimeError("Local mechanism-stress configuration differs from executed run")
    for name in INPUT_FILES:
        if not (input_dir / name).is_file():
            raise FileNotFoundError(input_dir / name)
    audits = pd.read_csv(input_dir / "transformation_audits.csv")
    summary = pd.read_csv(input_dir / "validation_metrics_summary.csv")
    inference = pd.read_csv(input_dir / "paired_hierarchical_bootstrap.csv")
    per_user = pd.read_parquet(input_dir / "validation_metrics_per_user.parquet")
    verification = validate_factorial(
        audits, summary, inference, per_user,
        [int(seed) for seed in manifest["seeds"]], int(manifest["validation_queries"]),
    )
    verification["maximum_summary_recalculation_error"] = verify_summary(per_user, summary)
    effects = publication_effects(inference)
    paired = itemknn_seed_effects(summary)
    overall = itemknn_overall(paired)
    cohorts = cohort_descriptives(per_user)
    significant = publication_effects(significant_rows(inference))
    tables, figures = output_dir / "tables", output_dir / "figures"
    generated: list[Path] = []
    generated += write_table(effects, tables / "table_mechanism_effects")
    generated += write_table(significant, tables / "table_fdr_significant_effects")
    generated += write_table(paired, tables / "table_itemknn_seed_effects")
    generated += write_table(overall, tables / "table_itemknn_overall_effect")
    generated += write_table(cohorts, tables / "table_itemknn_cohort_descriptives")
    style()
    generated += paired_itemknn_figure(paired, figures / "figure_1_itemknn_paired_seeds")
    generated += effect_heatmap(inference, figures / "figure_2_model_mechanism_effects")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_hashes = pd.DataFrame([{
        "path": name, "sha256": sha256(input_dir / name),
        "bytes": (input_dir / name).stat().st_size,
    } for name in INPUT_FILES])
    source_hash_path = output_dir / "source_artifact_checksums.csv"
    source_hashes.to_csv(source_hash_path, index=False)
    generated.append(source_hash_path)
    report = output_dir / "mechanism_stress_summary.md"
    recall = overall[overall.Metric == "Recall@10"].iloc[0]
    ndcg = overall[overall.Metric == "NDCG@10"].iloc[0]
    report.write_text(
        "# B2B mechanism stress summary\n\n"
        "Exploratory post-hoc analysis on frozen G3-U2S releases and real validation.\n\n"
        f"- Basket Item-kNN Recall@10 relative change: {recall['Relative change']:.1%}.\n"
        f"- Basket Item-kNN NDCG@10 relative change: {ndcg['Relative change']:.1%}.\n"
        f"- Negative paired effects: {int(recall['Seeds with negative delta'])}/10 seeds for Recall@10 and "
        f"{int(ndcg['Seeds with negative delta'])}/10 for NDCG@10.\n"
        f"- Effects surviving FDR q < 0.05: {len(significant)}.\n\n"
        "The analysis does not authorize generator retuning and does not use final-test data.\n",
        encoding="utf-8",
    )
    generated.append(report)
    if docs_assets is not None:
        docs_assets.mkdir(parents=True, exist_ok=True)
        for source, name in [
            (figures / "figure_1_itemknn_paired_seeds.png", "b2b_itemknn_mechanism_stress.png"),
            (figures / "figure_2_model_mechanism_effects.png", "b2b_model_mechanism_effects.png"),
        ]:
            target = docs_assets / name
            shutil.copy2(source, target)
    report_manifest = {
        "status": "PASS", "role": "reporting_only_from_validation_stress_results",
        "analysis_status": manifest["analysis_status"],
        "input_manifest_sha256": sha256(input_dir / "manifest.json"),
        "config_sha256": sha256(config_path), "verification": verification,
        "models_refitted": False, "test_data_used": False,
        "significant_fdr_effects": len(significant),
        "outputs": output_hashes(generated, output_dir),
    }
    manifest_path = output_dir / "paper_artifacts_manifest.json"
    manifest_path.write_text(json.dumps(report_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "PASS", "tables": 5, "figures": 2,
        "significant_fdr_effects": len(significant),
        "output_dir": str(output_dir),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="results/mechanism_stress/b2b/v1/multi_seed")
    parser.add_argument("--output-dir", default="results/paper/b2b_mechanism_stress")
    parser.add_argument("--config", default="configs/experiments/b2b_mechanism_stress.yaml")
    parser.add_argument("--docs-assets-dir", default=None)
    args = parser.parse_args()
    run(Path(args.input_dir), Path(args.output_dir), Path(args.config),
        Path(args.docs_assets_dir) if args.docs_assets_dir else None)


if __name__ == "__main__":
    main()
