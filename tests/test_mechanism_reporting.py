import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.mechanism_reporting import (
    itemknn_overall, itemknn_seed_effects, publication_effects,
)


def test_itemknn_tables_preserve_paired_seed_deltas():
    rows = []
    for seed, control, rewired in [(1, .4, .1), (2, .5, .2)]:
        for mechanism, value in [("control", control), ("basket_rewiring", rewired)]:
            rows.append({
                "model": "basket_item_knn", "mechanism": mechanism,
                "generator_seed": seed, "model_seed": 0,
                "recall_at_10": value, "ndcg_at_10": value / 2,
            })
    paired = itemknn_seed_effects(pd.DataFrame(rows))
    assert paired["Recall@10 delta"].tolist() == pytest.approx([-.3, -.3])
    overall = itemknn_overall(paired)
    recall = overall[overall.Metric == "Recall@10"].iloc[0]
    assert recall["Control mean"] == pytest.approx(.45)
    assert recall["Control SD"] == pytest.approx(2 ** -.5 / 10)
    assert recall["Rewired SD"] == pytest.approx(2 ** -.5 / 10)
    assert recall["Delta SD"] == pytest.approx(0.0)
    assert recall["Control mean ± SD"] == "0.45000 ± 0.07071"
    assert recall["Relative change"] == pytest.approx(-2 / 3)
    assert recall["Seeds with negative delta"] == 2


def test_publication_effects_marks_only_q_below_point_zero_five():
    base = {
        "model": "basket_item_knn", "mechanism": "basket_rewiring",
        "metric": "recall_at_10", "generator_seeds": 10, "users": 121,
        "delta_stress_minus_control": -.03, "ci95_lower": -.05,
        "ci95_upper": -.01, "seed_sign_consistency": 1.0,
        "exact_seed_signflip_p_value": .002,
    }
    frame = pd.DataFrame([{**base, "fdr_q_value": .049}, {**base, "fdr_q_value": .05}])
    result = publication_effects(frame)
    assert result["FDR significant"].tolist() == [True, False]
