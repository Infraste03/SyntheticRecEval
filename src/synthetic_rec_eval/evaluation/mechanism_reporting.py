from __future__ import annotations

import math

import numpy as np
import pandas as pd


MODELS = [
    "global_popularity", "recency_popularity", "basket_item_knn",
    "bpr_mf", "tifu_knn",
]
MECHANISMS = [
    "user_profile_decoupling", "temporal_permutation", "basket_rewiring",
]
METRICS = ["recall_at_10", "ndcg_at_10"]
DISPLAY_MODEL = {
    "global_popularity": "Popularity",
    "recency_popularity": "Recency-Popularity",
    "basket_item_knn": "Basket Item-kNN",
    "bpr_mf": "BPR-MF",
    "tifu_knn": "TIFU-KNN",
}
DISPLAY_MECHANISM = {
    "user_profile_decoupling": "User-profile decoupling",
    "temporal_permutation": "Temporal permutation",
    "basket_rewiring": "Within-user basket rewiring",
}
DISPLAY_METRIC = {"recall_at_10": "Recall@10", "ndcg_at_10": "NDCG@10"}


def validate_factorial(
    audits: pd.DataFrame, summary: pd.DataFrame, inference: pd.DataFrame,
    per_user: pd.DataFrame, seeds: list[int], validation_users: int,
) -> dict[str, int]:
    expected_audits = len(seeds) * 4
    expected_conditions = len(seeds) * 4 * (4 + 3)
    expected_inference = len(MODELS) * len(MECHANISMS) * len(METRICS)
    if len(audits) != expected_audits or not audits.status.eq("PASS").all():
        raise RuntimeError("Transformation audits are incomplete or contain failures")
    if len(summary) != expected_conditions:
        raise RuntimeError(
            f"Expected {expected_conditions} condition summaries, found {len(summary)}"
        )
    if len(inference) != expected_inference:
        raise RuntimeError(
            f"Expected {expected_inference} inferential rows, found {len(inference)}"
        )
    expected_rows = expected_conditions * validation_users
    if len(per_user) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} per-user rows, found {len(per_user)}")
    if per_user.query_id.nunique() != validation_users:
        raise RuntimeError("Validation user/query count does not match manifest")
    if set(pd.to_numeric(summary.generator_seed).astype(int)) != set(seeds):
        raise RuntimeError("Condition summary seed coverage differs from manifest")
    if per_user.task.nunique() != 1 or per_user.task.iloc[0] != "repeat_allowed":
        raise RuntimeError("Mechanism reporting expects only repeat_allowed rows")
    return {
        "audits": len(audits), "conditions": len(summary),
        "inference_rows": len(inference), "per_user_rows": len(per_user),
        "validation_users": validation_users,
    }


def verify_summary(per_user: pd.DataFrame, summary: pd.DataFrame) -> float:
    recalculated = per_user.groupby(
        ["model", "mechanism", "generator_seed", "model_seed"],
        dropna=False, as_index=False,
    )[METRICS].mean()
    merged = recalculated.merge(
        summary[["model", "mechanism", "generator_seed", "model_seed", *METRICS]],
        on=["model", "mechanism", "generator_seed", "model_seed"],
        suffixes=("_recalculated", "_stored"), validate="one_to_one",
    )
    differences = []
    for metric in METRICS:
        differences.extend((
            merged[f"{metric}_recalculated"] - merged[f"{metric}_stored"]
        ).abs().tolist())
    maximum = float(max(differences, default=0.0))
    if maximum > 1e-12:
        raise RuntimeError(f"Stored summary differs from per-user recomputation: {maximum}")
    return maximum


def publication_effects(inference: pd.DataFrame) -> pd.DataFrame:
    required = {
        "model", "mechanism", "metric", "generator_seeds", "users",
        "delta_stress_minus_control", "ci95_lower", "ci95_upper",
        "seed_sign_consistency", "exact_seed_signflip_p_value", "fdr_q_value",
    }
    missing = required - set(inference.columns)
    if missing:
        raise ValueError(f"Inference table missing columns: {sorted(missing)}")
    table = inference.copy()
    table["Model"] = table.model.map(DISPLAY_MODEL)
    table["Perturbation"] = table.mechanism.map(DISPLAY_MECHANISM)
    table["Metric"] = table.metric.map(DISPLAY_METRIC)
    table["FDR significant"] = table.fdr_q_value < 0.05
    return table[[
        "Model", "Perturbation", "Metric", "generator_seeds", "users",
        "delta_stress_minus_control", "ci95_lower", "ci95_upper",
        "seed_sign_consistency", "exact_seed_signflip_p_value", "fdr_q_value",
        "FDR significant",
    ]].rename(columns={
        "generator_seeds": "Generator seeds", "users": "Users",
        "delta_stress_minus_control": "Delta", "ci95_lower": "CI95 lower",
        "ci95_upper": "CI95 upper", "seed_sign_consistency": "Seed sign consistency",
        "exact_seed_signflip_p_value": "Exact seed p", "fdr_q_value": "FDR q",
    })


def itemknn_seed_effects(summary: pd.DataFrame) -> pd.DataFrame:
    selected = summary[
        summary.model.eq("basket_item_knn")
        & summary.mechanism.isin(["control", "basket_rewiring"])
    ]
    averaged = selected.groupby(
        ["generator_seed", "mechanism"], as_index=False
    )[METRICS].mean()
    table = averaged.pivot(index="generator_seed", columns="mechanism", values=METRICS)
    rows = []
    for seed in sorted(table.index):
        row = {"Generator seed": int(seed)}
        for metric in METRICS:
            control = float(table.loc[seed, (metric, "control")])
            rewired = float(table.loc[seed, (metric, "basket_rewiring")])
            row[f"{DISPLAY_METRIC[metric]} control"] = control
            row[f"{DISPLAY_METRIC[metric]} rewired"] = rewired
            row[f"{DISPLAY_METRIC[metric]} delta"] = rewired - control
        rows.append(row)
    return pd.DataFrame(rows)


def itemknn_overall(itemknn: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ("Recall@10", "NDCG@10"):
        control = float(itemknn[f"{metric} control"].mean())
        rewired = float(itemknn[f"{metric} rewired"].mean())
        control_sd = float(itemknn[f"{metric} control"].std(ddof=1))
        rewired_sd = float(itemknn[f"{metric} rewired"].std(ddof=1))
        delta_sd = float(itemknn[f"{metric} delta"].std(ddof=1))
        delta = rewired - control
        rows.append({
            "Metric": metric,
            "Control mean": control, "Control SD": control_sd,
            "Control mean ± SD": f"{control:.5f} ± {control_sd:.5f}",
            "Rewired mean": rewired, "Rewired SD": rewired_sd,
            "Rewired mean ± SD": f"{rewired:.5f} ± {rewired_sd:.5f}",
            "Absolute delta": delta, "Delta SD": delta_sd,
            "Delta mean ± SD": f"{delta:.5f} ± {delta_sd:.5f}",
            "Relative change": delta / control if control else math.nan,
            "Seeds with negative delta": int((itemknn[f"{metric} delta"] < 0).sum()),
            "Generator seeds": len(itemknn),
        })
    return pd.DataFrame(rows)


def cohort_descriptives(per_user: pd.DataFrame) -> pd.DataFrame:
    frame = per_user[
        per_user.model.eq("basket_item_knn")
        & per_user.mechanism.isin(["control", "basket_rewiring"])
    ].copy()
    # There is one Item-kNN condition per generator seed.
    grouped = frame.groupby(
        ["cohort", "generator_seed", "mechanism"], as_index=False
    )[METRICS].mean()
    table = grouped.pivot_table(
        index=["cohort", "generator_seed"], columns="mechanism", values=METRICS
    )
    rows = []
    for cohort in sorted(table.index.get_level_values(0).unique()):
        subset = table.xs(cohort, level=0)
        for metric in METRICS:
            control = subset[(metric, "control")]
            rewired = subset[(metric, "basket_rewiring")]
            delta = rewired - control
            rows.append({
                "Cohort": cohort, "Metric": DISPLAY_METRIC[metric],
                "Control mean": float(control.mean()),
                "Control SD": float(control.std(ddof=1)),
                "Rewired mean": float(rewired.mean()),
                "Rewired SD": float(rewired.std(ddof=1)),
                "Mean delta": float(delta.mean()),
                "Delta SD": float(delta.std(ddof=1)),
                "Seeds with negative delta": int((delta < 0).sum()),
                "Generator seeds": len(subset),
                "Inferential status": "descriptive only",
            })
    return pd.DataFrame(rows)


def significant_rows(inference: pd.DataFrame) -> pd.DataFrame:
    return inference[inference.fdr_q_value < 0.05].copy()
