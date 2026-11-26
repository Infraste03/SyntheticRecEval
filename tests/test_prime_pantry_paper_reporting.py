from pathlib import Path

import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.prime_pantry_paper_reporting import (
    MODELS, PRIMARY_METRICS, SOURCES, primary_bootstrap, primary_performance,
    primary_rank_preservation,
)


def _performance() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "model": model, "source": source, "task": "repeat_allowed",
            "ndcg_at_10_mean": .1, "ndcg_at_10_std": .01,
            "recall_at_10_mean": .2, "recall_at_10_std": .02,
        }
        for model in MODELS for source in SOURCES
    ])


def test_primary_performance_requires_complete_factorial_design():
    frame = _performance()
    assert len(primary_performance(frame)) == 12
    with pytest.raises(RuntimeError, match="Expected 12"):
        primary_performance(frame.iloc[:-1])


def test_primary_rank_preservation_requires_two_sources_and_metrics():
    frame = pd.DataFrame([
        {
            "source": source, "task": "repeat_allowed", "metric": metric,
            "spearman_model_rank_correlation": .4,
            "kendall_model_rank_correlation": .33,
            "best_model_agreement": True, "pairwise_order_agreement": 2 / 3,
            "rank_reversal_count": 2,
        }
        for source in SOURCES[1:] for metric in PRIMARY_METRICS
    ])
    assert len(primary_rank_preservation(frame)) == 4
    with pytest.raises(RuntimeError, match="Expected 4"):
        primary_rank_preservation(frame.iloc[:-1])


def test_primary_bootstrap_rejects_missing_contrast():
    pairs = [("G1_aggregate", "real_training"),
             ("G2_behavior_aware", "real_training"),
             ("G2_behavior_aware", "G1_aggregate")]
    frame = pd.DataFrame([
        {
            "model": model, "task": "repeat_allowed", "metric": metric,
            "left_source": left, "right_source": right, "queries": 10,
            "delta_left_minus_right": 0, "ci95_lower": -.1, "ci95_upper": .1,
            "two_sided_p": .5, "holm_adjusted_p": 1,
            "holm_significant_0_05": False,
        }
        for model in MODELS for metric in PRIMARY_METRICS for left, right in pairs
    ])
    assert len(primary_bootstrap(frame)) == 24
    with pytest.raises(RuntimeError, match="Expected 24"):
        primary_bootstrap(frame.iloc[:-1])
