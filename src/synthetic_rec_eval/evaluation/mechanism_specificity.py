from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from synthetic_rec_eval.evaluation.fidelity_utility_alignment import (
    benjamini_hochberg,
)


TARGET_MODEL = "basket_item_knn"
COMPARATORS = [
    "global_popularity",
    "recency_popularity",
    "bpr_mf",
    "tifu_knn",
]
METRICS = ["recall_at_10", "ndcg_at_10"]


def exact_signflip(values: pd.Series) -> tuple[float, float]:
    """Exact two-sided paired randomization test at generator-seed level."""
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
    if not 1 <= len(array) <= 20:
        raise ValueError("Exact sign-flip requires between 1 and 20 seed effects")
    observed = abs(float(array.mean()))
    signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=len(array))))
    null = (signs * array).mean(axis=1)
    p_value = float(np.mean(np.abs(null) >= observed - 1e-15))
    nonzero = array[array != 0]
    if not len(nonzero):
        consistency = 1.0
    else:
        direction = np.sign(array.mean())
        consistency = (
            float(max(np.mean(nonzero < 0), np.mean(nonzero > 0)))
            if direction == 0
            else float(np.mean(np.sign(nonzero) == direction))
        )
    return p_value, consistency


def prepare_release_user_effects(per_user: pd.DataFrame) -> pd.DataFrame:
    required = {
        "model", "mechanism", "generator_seed", "model_seed", "query_id",
        "task", *METRICS,
    }
    missing = required - set(per_user.columns)
    if missing:
        raise ValueError(f"Per-user results missing columns: {sorted(missing)}")
    frame = per_user[
        per_user.task.eq("repeat_allowed")
        & per_user.mechanism.isin(["control", "basket_rewiring"])
        & per_user.model.isin([TARGET_MODEL, *COMPARATORS])
    ].copy()
    # Model seeds are repeated optimization runs inside a synthetic release, not
    # independent synthetic releases. Average them before seed-level inference.
    frame = frame.groupby(
        ["model", "mechanism", "generator_seed", "query_id"], as_index=False
    )[METRICS].mean()
    counts = frame.groupby(["model", "mechanism"]).generator_seed.nunique()
    if len(counts) != 2 * (1 + len(COMPARATORS)) or counts.nunique() != 1:
        raise RuntimeError("Incomplete model/mechanism/seed factorial coverage")
    return frame


def specificity_user_table(prepared: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        pivot = prepared.pivot(
            index=["generator_seed", "query_id"],
            columns=["model", "mechanism"],
            values=metric,
        )
        target = (
            pivot[(TARGET_MODEL, "basket_rewiring")]
            - pivot[(TARGET_MODEL, "control")]
        )
        for comparator in COMPARATORS:
            comparator_effect = (
                pivot[(comparator, "basket_rewiring")]
                - pivot[(comparator, "control")]
            )
            contrast = target - comparator_effect
            part = contrast.rename("specificity_contrast").reset_index()
            part["metric"] = metric
            part["target_model"] = TARGET_MODEL
            part["comparator_model"] = comparator
            rows.append(part)
    result = pd.concat(rows, ignore_index=True)
    if result.specificity_contrast.isna().any():
        raise RuntimeError("Specificity contrast contains unmatched or missing queries")
    return result


def specificity_inference(
    user_contrasts: pd.DataFrame,
    *,
    resamples: int,
    random_seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    rows = []
    for (metric, comparator), group in user_contrasts.groupby(
        ["metric", "comparator_model"], sort=True
    ):
        matrix = group.pivot(
            index="generator_seed", columns="query_id",
            values="specificity_contrast",
        )
        if matrix.isna().any().any():
            raise RuntimeError("Specificity matrix is not a complete paired design")
        values = matrix.to_numpy(float)
        seed_effects = matrix.mean(axis=1)
        observed = float(values.mean())
        exact_p, consistency = exact_signflip(seed_effects)
        draws = np.empty(resamples, dtype=float)
        for index in range(resamples):
            seed_indices = rng.integers(0, values.shape[0], values.shape[0])
            user_indices = rng.integers(0, values.shape[1], values.shape[1])
            draws[index] = values[np.ix_(seed_indices, user_indices)].mean()
        rows.append({
            "target_model": TARGET_MODEL,
            "comparator_model": comparator,
            "metric": metric,
            "generator_seeds": values.shape[0],
            "users": values.shape[1],
            "specificity_delta": observed,
            "seed_delta_sd": float(seed_effects.std(ddof=1)),
            "ci95_lower": float(np.quantile(draws, .025)),
            "ci95_upper": float(np.quantile(draws, .975)),
            "exact_seed_signflip_p_value": exact_p,
            "seed_sign_consistency": consistency,
        })
    result = pd.DataFrame(rows)
    result["fdr_q_value"] = result.groupby("metric")[
        "exact_seed_signflip_p_value"
    ].transform(benjamini_hochberg)
    result["fdr_significant"] = result.fdr_q_value < .05
    return result

