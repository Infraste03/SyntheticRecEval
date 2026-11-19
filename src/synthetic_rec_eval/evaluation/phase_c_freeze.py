from __future__ import annotations

import math
from typing import Iterable

import pandas as pd


_T_CRITICAL_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def mean_ci95(values: pd.Series) -> tuple[float, float]:
    """Return mean and two-sided 95% Student-t half-width."""
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return math.nan, math.nan
    mean = float(numeric.mean())
    if len(numeric) == 1:
        return mean, math.nan
    critical = _T_CRITICAL_975.get(len(numeric) - 1, 1.96)
    half_width = critical * float(numeric.std(ddof=1)) / math.sqrt(len(numeric))
    return mean, half_width


def paired_utility_checks(
    metrics: pd.DataFrame,
    category: str,
    tolerances: dict[str, float],
    baseline_variant: str = "G3-U2",
    candidate_variant: str = "G3-U2S",
) -> pd.DataFrame:
    """Compare candidate and baseline on identical utility seeds."""
    subset = metrics[
        (metrics["category"] == category)
        & metrics["metric"].isin(tolerances)
        & metrics["variant"].isin([baseline_variant, candidate_variant])
    ].copy()
    keys = ["seed", "category", "metric"]
    wide = subset.pivot(index=keys, columns="variant", values=["value", "absolute_error"])
    rows: list[dict] = []
    for metric, tolerance in tolerances.items():
        try:
            frame = wide.xs(metric, level="metric")
        except KeyError:
            raise ValueError(f"Missing {category} metric: {metric}") from None
        if baseline_variant not in frame["value"] or candidate_variant not in frame["value"]:
            raise ValueError(f"Missing paired variants for {category}/{metric}")
        baseline = pd.to_numeric(frame[("value", baseline_variant)], errors="coerce")
        candidate = pd.to_numeric(frame[("value", candidate_variant)], errors="coerce")
        if category == "fidelity":
            baseline_error = pd.to_numeric(
                frame[("absolute_error", baseline_variant)], errors="coerce"
            )
            candidate_error = pd.to_numeric(
                frame[("absolute_error", candidate_variant)], errors="coerce"
            )
            degradation = candidate_error - baseline_error
            interpretation = "increase_in_absolute_error"
        elif category == "structure":
            degradation = baseline - candidate
            interpretation = "decrease_in_metric_value"
        else:
            raise ValueError(f"Unsupported utility category: {category}")
        degradation_mean, half_width = mean_ci95(degradation)
        upper = degradation_mean + half_width
        rows.append({
            "dimension": "phase_a_fidelity" if category == "fidelity" else "phase_b_structure",
            "metric": metric,
            "baseline_variant": baseline_variant,
            "candidate_variant": candidate_variant,
            "n_pairs": int(degradation.notna().sum()),
            "baseline_mean": float(baseline.mean()),
            "candidate_mean": float(candidate.mean()),
            "candidate_minus_baseline": float((candidate - baseline).mean()),
            "decision_quantity": degradation_mean,
            "decision_quantity_ci95_half_width": half_width,
            "decision_quantity_ci95_upper": upper,
            "tolerance": float(tolerance),
            "decision_rule": interpretation,
            "status": "PASS" if upper <= float(tolerance) else "FAIL",
        })
    return pd.DataFrame(rows)


def paired_privacy_checks(
    folds: pd.DataFrame,
    activity_stratum: str,
    metrics: Iterable[str],
    primary_metrics: Iterable[str] | None = None,
    baseline_variant: str = "G3-U2",
    candidate_variant: str = "G3-U2S",
) -> pd.DataFrame:
    """Compare privacy AUCs by repeat after pairing identical folds."""
    primary = set(metrics if primary_metrics is None else primary_metrics)
    subset = folds[
        (folds["activity_stratum"] == activity_stratum)
        & folds["variant"].isin([baseline_variant, candidate_variant])
    ].copy()
    keys = ["repeat", "fold", "partition", "activity_stratum"]
    rows: list[dict] = []
    for metric in metrics:
        if metric not in subset:
            raise ValueError(f"Missing privacy metric: {metric}")
        wide = subset.pivot(index=keys, columns="variant", values=metric)
        if baseline_variant not in wide or candidate_variant not in wide:
            raise ValueError(f"Missing paired privacy variants for {metric}")
        wide["delta"] = wide[candidate_variant] - wide[baseline_variant]
        repeat_delta = wide["delta"].groupby(level="repeat").mean()
        delta_mean, half_width = mean_ci95(repeat_delta)
        upper = delta_mean + half_width
        is_primary = metric in primary
        rows.append({
            "dimension": "phase_c_privacy",
            "metric": metric,
            "activity_stratum": activity_stratum,
            "baseline_variant": baseline_variant,
            "candidate_variant": candidate_variant,
            "n_pairs": int(wide["delta"].notna().sum()),
            "n_independent_repeats": int(repeat_delta.notna().sum()),
            "baseline_mean": float(wide[baseline_variant].mean()),
            "candidate_mean": float(wide[candidate_variant].mean()),
            "candidate_minus_baseline": float(wide["delta"].mean()),
            "decision_quantity": delta_mean,
            "decision_quantity_ci95_half_width": half_width,
            "decision_quantity_ci95_upper": upper,
            "tolerance": 0.0,
            "decision_rule": "candidate_auc_minus_baseline_auc",
            "is_gate": is_primary,
            "status": (
                "PASS" if is_primary and upper < 0.0
                else "FAIL" if is_primary
                else "REPORT"
            ),
        })
    return pd.DataFrame(rows)
