import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.mechanism_specificity import (
    exact_signflip,
    prepare_release_user_effects,
    specificity_inference,
    specificity_user_table,
)


def artificial_results() -> pd.DataFrame:
    rows = []
    models = [
        "basket_item_knn", "global_popularity", "recency_popularity",
        "bpr_mf", "tifu_knn",
    ]
    for seed in range(10):
        for query in ["q1", "q2", "q3"]:
            for model in models:
                model_seeds = [1, 2, 3] if model == "bpr_mf" else [0]
                for model_seed in model_seeds:
                    for mechanism in ["control", "basket_rewiring"]:
                        value = .5
                        if mechanism == "basket_rewiring":
                            value -= .3 if model == "basket_item_knn" else .05
                        rows.append({
                            "model": model, "mechanism": mechanism,
                            "generator_seed": seed, "model_seed": model_seed,
                            "query_id": query, "task": "repeat_allowed",
                            "recall_at_10": value, "ndcg_at_10": value / 2,
                        })
    return pd.DataFrame(rows)


def test_specificity_is_paired_difference_of_perturbation_effects():
    prepared = prepare_release_user_effects(artificial_results())
    contrasts = specificity_user_table(prepared)
    recall = contrasts[contrasts.metric == "recall_at_10"]
    assert len(recall) == 10 * 3 * 4
    assert recall.specificity_contrast.unique() == pytest.approx([-.25])


def test_specificity_inference_uses_ten_release_effects_and_fdr():
    prepared = prepare_release_user_effects(artificial_results())
    contrasts = specificity_user_table(prepared)
    result = specificity_inference(contrasts, resamples=200, random_seed=7)
    assert len(result) == 8
    assert result.generator_seeds.eq(10).all()
    assert result.users.eq(3).all()
    assert result.seed_sign_consistency.eq(1).all()
    assert result.exact_seed_signflip_p_value.eq(2 / 2**10).all()
    assert result.fdr_significant.all()
    assert (result.ci95_upper < 0).all()


def test_exact_signflip_rejects_more_than_twenty_units():
    with pytest.raises(ValueError, match="between 1 and 20"):
        exact_signflip(pd.Series([-1.0] * 21))

