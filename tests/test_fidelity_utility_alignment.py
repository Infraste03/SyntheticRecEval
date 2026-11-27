import math

import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.fidelity_utility_alignment import (
    alignment_statistics, benjamini_hochberg, family_scores,
    stratified_rank_correlation, symmetric_relative_error,
)


def test_symmetric_error_is_bounded_and_scale_free():
    assert symmetric_relative_error(10, 10) == 0
    assert symmetric_relative_error(0, 0) == 0
    assert symmetric_relative_error(10, 20) == pytest.approx(1 / 3)
    assert symmetric_relative_error(100, 200) == pytest.approx(1 / 3)


def test_family_scores_use_only_predeclared_metrics():
    frame = pd.DataFrame({
        "domain": ["x"] * 3, "source": ["G1"] * 3,
        "generator_seed": [1] * 3, "metric": ["a", "b", "ignored"],
        "real": [10, 0, 1], "synthetic": [20, 0, 100],
    })
    result = family_scores(frame, {"family": ["a", "b"]}).iloc[0]
    assert result.metrics_available == 2
    assert result.family_error == pytest.approx(1 / 6)


def test_stratified_correlation_removes_between_generator_ordering():
    # Opposite within-stratum relationships dominate even though strata have
    # very different absolute levels.
    x = pd.Series([1, 2, 3, 101, 102, 103])
    y = pd.Series([3, 2, 1, 103, 102, 101])
    strata = pd.Series(["G1"] * 3 + ["G2"] * 3)
    assert stratified_rank_correlation(x, y, strata) == pytest.approx(-1)


def test_alignment_statistics_are_deterministic():
    frame = pd.DataFrame({
        "source": ["G1"] * 5 + ["G2"] * 5,
        "family_error": list(range(5)) + list(range(5)),
        "utility_gap": list(range(5)) + list(range(5)),
    })
    left = alignment_statistics(frame, resamples=100, permutations=100, seed=7)
    right = alignment_statistics(frame, resamples=100, permutations=100, seed=7)
    assert left == right
    assert left["stratified_rank_correlation"] == pytest.approx(1)


def test_constant_family_error_is_declared_noninformative():
    frame = pd.DataFrame({
        "source": ["G1"] * 5 + ["G2"] * 5,
        "family_error": [0.0] * 10,
        "utility_gap": list(range(5)) + list(range(5)),
    })
    result = alignment_statistics(frame, resamples=20, permutations=20, seed=3)
    assert result["status"] == "INSUFFICIENT_WITHIN_SOURCE_VARIATION"
    assert math.isnan(result["permutation_p_value"])


def test_bh_is_monotone_and_preserves_missing():
    result = benjamini_hochberg(pd.Series([0.01, 0.04, 0.03, math.nan]))
    assert result.iloc[:3].tolist() == pytest.approx([0.03, 0.04, 0.04])
    assert math.isnan(result.iloc[3])


def test_b2b_per_user_cohorts_are_pooled_not_filtered_out():
    from scripts.analyze_fidelity_utility_alignment import utility_from_per_user_frame

    rows = []
    for source, generator_seed, value in [("Real", math.nan, .4), ("G1", 3101, .3)]:
        for user, cohort in [("u1", "orders_1_5"), ("u2", "orders_6_20")]:
            rows.append({
                "user_id": user, "cohort": cohort, "model": "global_popularity",
                "task": "repeat_allowed", "source": source,
                "generator_seed": generator_seed, "model_seed": 0,
                "recall_at_10": value, "ndcg_at_10": value,
            })
    result = utility_from_per_user_frame(pd.DataFrame(rows))
    assert len(result) == 2
    assert set(result.domain) == {"b2b"}
    assert result.utility_gap.tolist() == pytest.approx([.1, .1])
