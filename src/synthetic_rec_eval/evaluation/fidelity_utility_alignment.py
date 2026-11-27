from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd


def symmetric_relative_error(real: float, synthetic: float) -> float:
    """Bounded scale-free discrepancy; zero only for exact agreement."""
    if not (math.isfinite(real) and math.isfinite(synthetic)):
        return math.nan
    denominator = abs(real) + abs(synthetic)
    return abs(real - synthetic) / denominator if denominator else 0.0


def family_scores(
    fidelity: pd.DataFrame, families: dict[str, Iterable[str]]
) -> pd.DataFrame:
    """Collapse pre-specified fidelity metrics without fitting outcome weights."""
    required = {"domain", "source", "generator_seed", "metric", "real", "synthetic"}
    missing = required - set(fidelity.columns)
    if missing:
        raise ValueError(f"Missing fidelity columns: {sorted(missing)}")
    frame = fidelity.copy()
    frame["scaled_error"] = [
        symmetric_relative_error(float(real), float(synthetic))
        for real, synthetic in zip(frame.real, frame.synthetic)
    ]
    rows: list[dict] = []
    for family, metrics in families.items():
        selected = frame[frame.metric.isin(set(metrics))]
        for keys, group in selected.groupby(
            ["domain", "source", "generator_seed"], dropna=False, sort=False
        ):
            values = group.scaled_error.dropna()
            rows.append({
                "domain": keys[0], "source": keys[1],
                "generator_seed": int(keys[2]), "fidelity_family": family,
                "family_error": float(values.mean()) if len(values) else math.nan,
                "metrics_available": int(len(values)),
                "metrics_expected": int(len(set(metrics))),
            })
    return pd.DataFrame(rows)


def _rank_within_group(values: pd.Series, groups: pd.Series) -> pd.Series:
    return values.groupby(groups).rank(method="average", pct=True)


def stratified_rank_correlation(
    x: pd.Series, y: pd.Series, strata: pd.Series
) -> float:
    """Pearson correlation of percentile ranks computed within each stratum."""
    frame = pd.DataFrame({"x": x, "y": y, "stratum": strata}).dropna()
    if len(frame) < 4 or frame.stratum.nunique() < 1:
        return math.nan
    rx = _rank_within_group(frame.x, frame.stratum)
    ry = _rank_within_group(frame.y, frame.stratum)
    value = rx.corr(ry)
    return float(value) if pd.notna(value) else math.nan


def alignment_statistics(
    frame: pd.DataFrame, *, resamples: int = 5000, permutations: int = 5000,
    seed: int = 271828,
) -> dict[str, float | int]:
    """Estimate within-generator rank alignment with seed-level uncertainty."""
    data = frame[["source", "family_error", "utility_gap"]].dropna().copy()
    informative = [
        source for source, group in data.groupby("source")
        if group.family_error.nunique() > 1 and group.utility_gap.nunique() > 1
    ]
    data = data[data.source.isin(informative)].copy()
    if len(informative) < 2 or len(data) < 8:
        return {
            "observations": int(len(data)), "sources": int(data.source.nunique()),
            "informative_sources": int(len(informative)),
            "stratified_rank_correlation": math.nan, "pooled_spearman": math.nan,
            "ci95_lower": math.nan, "ci95_upper": math.nan,
            "permutation_p_value": math.nan, "bootstrap_valid_resamples": 0,
            "status": "INSUFFICIENT_WITHIN_SOURCE_VARIATION",
        }
    observed = stratified_rank_correlation(
        data.family_error, data.utility_gap, data.source
    )
    if math.isfinite(observed) and abs(observed) < 1e-12:
        observed = 0.0
    pooled = data.family_error.rank().corr(data.utility_gap.rank())
    rng = np.random.default_rng(seed)
    strata = [group.reset_index(drop=True) for _, group in data.groupby("source")]
    boot = []
    for _ in range(resamples):
        sample = pd.concat([
            group.iloc[rng.integers(0, len(group), len(group))] for group in strata
        ], ignore_index=True)
        boot.append(stratified_rank_correlation(
            sample.family_error, sample.utility_gap, sample.source
        ))
    finite_boot = np.asarray([value for value in boot if math.isfinite(value)])
    extreme = 0
    if observed == 0.0:
        extreme = permutations
    elif math.isfinite(observed):
        for _ in range(permutations):
            permuted = data.copy()
            permuted["utility_gap"] = permuted.groupby("source").utility_gap.transform(
                lambda values: rng.permutation(values.to_numpy())
            )
            value = stratified_rank_correlation(
                permuted.family_error, permuted.utility_gap, permuted.source
            )
            extreme += int(math.isfinite(value) and abs(value) >= abs(observed))
    return {
        "observations": int(len(data)), "sources": int(data.source.nunique()),
        "informative_sources": int(len(informative)),
        "stratified_rank_correlation": observed,
        "pooled_spearman": float(pooled) if pd.notna(pooled) else math.nan,
        "ci95_lower": float(np.quantile(finite_boot, .025)) if len(finite_boot) else math.nan,
        "ci95_upper": float(np.quantile(finite_boot, .975)) if len(finite_boot) else math.nan,
        "permutation_p_value": (extreme + 1) / (permutations + 1),
        "bootstrap_valid_resamples": int(len(finite_boot)),
        "status": "OK",
    }


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    values = pd.to_numeric(p_values, errors="coerce")
    valid = values.dropna().sort_values()
    result = pd.Series(math.nan, index=values.index, dtype=float)
    if valid.empty:
        return result
    adjusted = valid * len(valid) / np.arange(1, len(valid) + 1)
    adjusted = np.minimum.accumulate(adjusted.iloc[::-1])[::-1].clip(upper=1.0)
    result.loc[valid.index] = adjusted
    return result
