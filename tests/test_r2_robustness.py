import pandas as pd

from scripts.evaluate_b2b_recommender_r2 import (
    hyperparameter_selection_stability, paired_two_level_bootstrap,
)


def test_hyperparameter_bootstrap_is_complete_and_reproducible():
    rows = []
    for user, better in [("u1", 0.9), ("u2", 0.8), ("u3", 0.7)]:
        rows.extend([
            {"query_id": user, "neighbor_k": 5, "shrinkage": 10.0,
             "ndcg_at_10": better, "recall_at_10": better},
            {"query_id": user, "neighbor_k": 20, "shrinkage": 10.0,
             "ndcg_at_10": 0.1, "recall_at_10": 0.1},
        ])
    first = hyperparameter_selection_stability(pd.DataFrame(rows), 12, 100)
    second = hyperparameter_selection_stability(pd.DataFrame(rows), 12, 100)
    pd.testing.assert_frame_equal(first, second)
    winner = first.iloc[0]
    assert winner.neighbor_k == 5
    assert winner.selection_probability == 1
    assert first.selection_probability.sum() == 1


def test_two_level_bootstrap_pairs_users_and_detects_clear_advantage():
    rows = []
    for task in ["repeat_allowed", "unseen_only"]:
        for cohort, users in [("orders_1_5", ["u1", "u2"])]:
            for user in users:
                rows.append({
                    "task": task, "cohort": cohort, "query_id": user,
                    "source": "Real", "generator_seed": None,
                    "recall_at_10": 0.5, "ndcg_at_10": 0.5,
                    "hit_rate_at_10": 0.5,
                })
                for source, value in [("G1", 0.1), ("G2", 0.2), ("G3-U2S", 0.4)]:
                    for seed in [1, 2]:
                        rows.append({
                            "task": task, "cohort": cohort, "query_id": user,
                            "source": source, "generator_seed": seed,
                            "recall_at_10": value, "ndcg_at_10": value,
                            "hit_rate_at_10": value,
                        })
    result = paired_two_level_bootstrap(pd.DataFrame(rows), 42, 100)
    comparison = result[
        (result.task == "repeat_allowed")
        & (result.cohort == "all")
        & (result.metric == "ndcg_at_10")
        & (result.left_source == "G3-U2S")
        & (result.right_source == "G1")
    ].iloc[0]
    assert comparison.delta_left_minus_right > 0
    assert comparison.ci95_lower > 0
    assert comparison.probability_delta_gt_zero == 1
