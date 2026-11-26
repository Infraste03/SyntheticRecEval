from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PRIMARY_MODELS = [
    "global_popularity",
    "recency_popularity",
    "basket_item_knn",
    "bpr_mf",
    "tifu_knn",
]
SOURCES = ["Real", "G1", "G2", "G3-U2S"]
METRICS = ["recall_at_10", "ndcg_at_10"]

DISPLAY_MODEL = {
    "global_popularity": "Popularity",
    "recency_popularity": "Recency–Popularity",
    "basket_item_knn": "Basket Item-kNN",
    "bpr_mf": "BPR-MF",
    "tifu_knn": "TIFU-KNN",
}
DISPLAY_SOURCE = {"Real": "Real", "G1": "G1", "G2": "G2", "G3-U2S": "G3-U2S"}
DISPLAY_METRIC = {"recall_at_10": "Recall@10", "ndcg_at_10": "NDCG@10"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum_register(input_dir: Path, register: Path) -> dict[str, int]:
    if not register.is_file():
        raise FileNotFoundError(f"Missing frozen checksum register: {register}")
    rows = list(csv.DictReader(register.open(encoding="utf-8-sig", newline="")))
    if not rows:
        raise RuntimeError("Frozen checksum register is empty")
    failures: list[str] = []
    for row in rows:
        path = input_dir / row["relative_path"]
        if not path.is_file():
            failures.append(f"MISSING: {row['relative_path']}")
        elif sha256(path) != row["sha256"].lower():
            failures.append(f"HASH_MISMATCH: {row['relative_path']}")
        elif path.stat().st_size != int(row["bytes"]):
            failures.append(f"SIZE_MISMATCH: {row['relative_path']}")
    if failures:
        raise RuntimeError("Frozen input verification failed:\n" + "\n".join(failures[:20]))
    return {"registered_files": len(rows), "verification_failures": 0}


def require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def primary_metrics(summary: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        summary,
        ["model", "source", "task", "cohort", "metric", "users", "mean", "condition_std", "conditions"],
        "final_metrics_summary",
    )
    out = summary[
        summary.model.isin(PRIMARY_MODELS)
        & summary.source.isin(SOURCES)
        & summary.metric.isin(METRICS)
        & summary.task.eq("repeat_allowed")
        & summary.cohort.eq("all")
    ].copy()
    expected = len(PRIMARY_MODELS) * len(SOURCES) * len(METRICS)
    if len(out) != expected:
        raise RuntimeError(f"Expected {expected} primary metric rows, found {len(out)}")
    out["model_order"] = out.model.map({v: i for i, v in enumerate(PRIMARY_MODELS)})
    out["source_order"] = out.source.map({v: i for i, v in enumerate(SOURCES)})
    out["metric_order"] = out.metric.map({v: i for i, v in enumerate(METRICS)})
    return out.sort_values(["metric_order", "model_order", "source_order"]).drop(
        columns=["model_order", "source_order", "metric_order"]
    )


def primary_contrasts(bootstrap: pd.DataFrame) -> pd.DataFrame:
    required = [
        "model", "task", "cohort", "metric", "left_source", "right_source", "users",
        "delta_left_minus_right", "ci95_lower", "ci95_upper", "two_sided_p", "holm_adjusted_p",
    ]
    require_columns(bootstrap, required, "final_hierarchical_bootstrap")
    out = bootstrap[
        bootstrap.model.isin(PRIMARY_MODELS)
        & bootstrap.metric.isin(METRICS)
        & bootstrap.task.eq("repeat_allowed")
        & bootstrap.cohort.eq("all")
    ].copy()
    expected_pairs = {("G1", "Real"), ("G2", "Real"), ("G3-U2S", "Real"), ("G2", "G1"), ("G3-U2S", "G2")}
    out = out[out.apply(lambda r: (r.left_source, r.right_source) in expected_pairs, axis=1)]
    expected = len(PRIMARY_MODELS) * len(METRICS) * len(expected_pairs)
    if len(out) != expected:
        raise RuntimeError(f"Expected {expected} primary contrasts, found {len(out)}")
    out["holm_significant_0_05"] = out.holm_adjusted_p < 0.05
    return out.sort_values(["metric", "model", "left_source", "right_source"])


def secondary_metrics(summary: pd.DataFrame) -> pd.DataFrame:
    return summary[
        summary.model.isin(PRIMARY_MODELS)
        & summary.source.isin(SOURCES)
        & summary.metric.isin(METRICS)
        & (
            (summary.task.eq("unseen_only") & summary.cohort.eq("all"))
            | (summary.task.eq("repeat_allowed") & summary.cohort.eq("orders_1_5"))
        )
    ].copy().sort_values(["task", "cohort", "metric", "model", "source"])


def markdown_table(frame: pd.DataFrame) -> str:
    values = frame.copy()
    for column in values.select_dtypes(include=["float"]).columns:
        values[column] = values[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
    headers = [str(column) for column in values.columns]
    rows = [[str(value) for value in row] for row in values.itertuples(index=False, name=None)]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    render = lambda row: "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) + " |"
    return "\n".join([render(headers), "| " + " | ".join("-" * width for width in widths) + " |", *(render(row) for row in rows)]) + "\n"


def latex_table(frame: pd.DataFrame) -> str:
    def escape(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        text = str(value)
        for old, new in [
            ("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
            ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
            ("{", r"\{"), ("}", r"\}"),
        ]:
            text = text.replace(old, new)
        return text

    columns = "l" * len(frame.columns)
    header = " & ".join(escape(column) for column in frame.columns) + r" \\"
    body = [" & ".join(escape(value) for value in row) + r" \\" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header,
        r"\midrule", *body, r"\bottomrule", r"\end{tabular}", "",
    ])


def write_table(frame: pd.DataFrame, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    md_path = stem.with_suffix(".md")
    tex_path = stem.with_suffix(".tex")
    frame.to_csv(csv_path, index=False)
    md_path.write_text(markdown_table(frame), encoding="utf-8")
    tex_path.write_text(latex_table(frame), encoding="utf-8")
    return [csv_path, md_path, tex_path]


def paper_metric_table(primary: pd.DataFrame) -> pd.DataFrame:
    table = primary.copy()
    table["Model"] = table.model.map(DISPLAY_MODEL)
    table["Source"] = table.source.map(DISPLAY_SOURCE)
    table["Metric"] = table.metric.map(DISPLAY_METRIC)
    return table[["Model", "Source", "Metric", "users", "mean", "condition_std", "conditions"]].rename(
        columns={"users": "Users", "mean": "Mean", "condition_std": "Condition SD", "conditions": "Conditions"}
    )


def paper_contrast_table(contrasts: pd.DataFrame) -> pd.DataFrame:
    table = contrasts.copy()
    table["Model"] = table.model.map(DISPLAY_MODEL)
    table["Metric"] = table.metric.map(DISPLAY_METRIC)
    table["Contrast"] = table.left_source + " − " + table.right_source
    return table[[
        "Model", "Metric", "Contrast", "users", "delta_left_minus_right", "ci95_lower", "ci95_upper",
        "two_sided_p", "holm_adjusted_p", "holm_significant_0_05",
    ]].rename(columns={
        "users": "Users", "delta_left_minus_right": "Delta", "ci95_lower": "CI95 lower",
        "ci95_upper": "CI95 upper", "two_sided_p": "Raw p", "holm_adjusted_p": "Holm p",
        "holm_significant_0_05": "Holm significant",
    })


def output_hashes(paths: Iterable[Path], root: Path) -> list[dict[str, object]]:
    return [
        {"path": path.relative_to(root).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}
        for path in sorted(paths)
    ]
