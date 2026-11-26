import numpy as np
import pandas as pd
import pytest

from scripts.analyze_prime_pantry_r2_r3_comparison import bootstrap_mean, prepare_pairing


ANALYSIS = {
    "primary_metric": "ndcg_at_10",
    "secondary_metrics": ["recall_at_10"],
    "bpr_model_seeds": [4101, 4102, 4103],
}


def frames():
    r2 = pd.DataFrame(
        [
            {
                "source": "real_training",
                "generator_seed": np.nan,
                "task": "repeat_allowed",
                "query_id": query_id,
                "ndcg_at_10": value,
                "recall_at_10": value * 2,
            }
            for query_id, value in [("q1", 0.4), ("q2", 0.2)]
        ]
    )
    rows = []
    for query_id, base in [("q1", 0.1), ("q2", 0.05)]:
        for offset, model_seed in zip([0.0, 0.1, 0.2], [4101, 4102, 4103]):
            rows.append(
                {
                    "source": "real_training",
                    "generator_seed": np.nan,
                    "task": "repeat_allowed",
                    "query_id": query_id,
                    "model_seed": model_seed,
                    "ndcg_at_10": base + offset,
                    "recall_at_10": (base + offset) * 2,
                }
            )
    return r2, pd.DataFrame(rows)


def test_pairing_averages_bpr_seeds_then_computes_item_knn_minus_bpr():
    r2, r3 = frames()
    paired = prepare_pairing(r2, r3, ANALYSIS).set_index("query_id")
    assert paired.loc["q1", "ndcg_at_10_bpr"] == pytest.approx(0.2)
    assert paired.loc["q1", "ndcg_at_10_difference"] == pytest.approx(0.2)
    assert paired.loc["q2", "ndcg_at_10_bpr"] == pytest.approx(0.15)
    assert paired.loc["q2", "ndcg_at_10_difference"] == pytest.approx(0.05)


def test_pairing_rejects_missing_bpr_model_seed_for_any_query():
    r2, r3 = frames()
    incomplete = r3[~((r3.query_id == "q2") & (r3.model_seed == 4103))]
    with pytest.raises(RuntimeError, match="all registered model seeds"):
        prepare_pairing(r2, incomplete, ANALYSIS)


def test_bootstrap_mean_is_reproducible_for_registered_seed():
    values = np.array([-0.2, -0.1, 0.1, 0.4], dtype=float)
    first = bootstrap_mean(values, np.random.default_rng(5301), 200, 0.95)
    second = bootstrap_mean(values, np.random.default_rng(5301), 200, 0.95)
    assert first == second
    assert 0.0 <= first[2] <= 1.0
