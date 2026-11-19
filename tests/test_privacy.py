import numpy as np
import pandas as pd

from synthetic_rec_eval.evaluation import (
    basket_near_copy_summary, max_jaccard, max_weighted_jaccard, roc_auc,
    standardized_nearest_distance_ratios,
)


def test_auc_and_user_jaccard():
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    result = max_jaccard({"s": {"a", "b"}}, {"r": {"a", "b", "c"}})
    assert result["s"] == 2 / 3


def test_basket_near_copy_detects_exact_and_partial_matches():
    real = pd.DataFrame({
        "order_id": ["r1", "r1", "r2", "r2"],
        "item_id": ["a", "b", "c", "d"],
    })
    synthetic = pd.DataFrame({
        "order_id": ["s1", "s1", "s2", "s2", "s2"],
        "item_id": ["a", "b", "c", "d", "e"],
    })
    summary = basket_near_copy_summary(real, synthetic)
    assert summary["nearest_basket_jaccard_max"] == 1.0
    assert summary["nearest_basket_fraction_ge_0_95"] == 0.5
    assert summary["sampled_baskets_size_2_3"] == 2.0


def test_weighted_jaccard_emphasizes_rare_items():
    reference = {"r1": {"common", "rare"}, "r2": {"common", "other"}}
    result = max_weighted_jaccard(
        {"common_only": {"common"}, "rare_only": {"rare"}}, reference
    )
    assert result["rare_only"] > result["common_only"]


def test_nearest_distance_ratio_uses_two_closest_profiles():
    columns = {
        "orders": [1.0, 2.0, 10.0], "interactions": [1.0, 2.0, 10.0],
        "unique_items": [1.0, 2.0, 10.0], "repeat_rate": [0.0, 0.0, 0.0],
        "history_span_days": [0.0, 1.0, 9.0], "recency_days": [1.0, 2.0, 10.0],
        "basket_mean": [1.0, 1.0, 1.0], "basket_median": [1.0, 1.0, 1.0],
    }
    reference = pd.DataFrame({"user_id": ["r1", "r2", "r3"], **columns})
    query = reference.iloc[[0]].assign(user_id="q")
    ratio = standardized_nearest_distance_ratios(query, reference)
    assert ratio["q"] == 0.0
