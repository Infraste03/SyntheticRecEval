from pathlib import Path

import pandas as pd
import yaml

from scripts.evaluate_b2b_recommender_r3 import hierarchical_bootstrap


def test_r3_config_separates_generator_and_model_seeds_and_seals_test():
    config = yaml.safe_load(
        Path("configs/experiments/b2b_recommender_bpr.yaml").read_text(encoding="utf-8")
    )
    confirm = config["confirmatory"]
    assert len(confirm["generator_seeds"]) == 10
    assert len(confirm["model_seeds"]) == 3
    assert set(confirm["generator_seeds"]).isdisjoint(confirm["model_seeds"])
    assert confirm["test_status"] == "sealed"


def test_r3_selection_is_real_only_and_has_staged_robustness():
    config = yaml.safe_load(
        Path("configs/experiments/b2b_recommender_bpr.yaml").read_text(encoding="utf-8")
    )
    selection = config["selection"]
    assert selection["source"] == "real_training_to_real_validation"
    assert selection["primary_metric"] == "ndcg_at_10"
    assert len(selection["robustness_model_seeds"]) == 3
    assert selection["robustness_top_configurations"] == 3
    assert len(selection["model_candidates"]) == 8
    assert selection["epoch_refinement"] == [30, 60, 100]
    fold = selection["initial_fold_in"]
    assert fold["optimizer"] == "full_batch_backtracking"
    assert fold["max_iterations"] == 500
    assert fold["tolerance"] > 0
    assert selection["fold_in_regularization_candidates"] == [0.01, 0.1, 0.3]


def test_r3_script_has_identity_leakage_and_fold_in_guards():
    source = Path("scripts/evaluate_b2b_recommender_r3.py").read_text(encoding="utf-8")
    required = [
        "no_synthetic_user_identity_mapping",
        "Fold-in modified frozen item parameters",
        "test_not_loaded_or_evaluated",
        "selection_real_only",
        "selected_parameters_transferred_unchanged",
        "epoch_refinement_has_all_model_seeds",
        "fold_in_refinement_has_all_model_seeds",
        "fold_in_all_queries_converged",
    ]
    assert all(value in source for value in required)
    assert "manifest_path.parent.joinpath(*relative_parts)" in source


def test_r3_confirmatory_is_resumable_hierarchical_and_complete():
    source = Path("scripts/evaluate_b2b_recommender_r3.py").read_text(encoding="utf-8")
    required = [
        'choices=["select", "pilot", "confirm"]',
        '"--resume"',
        "all_93_conditions_complete",
        "hierarchical_bootstrap",
        "condition_complete",
        "save_condition",
        "test_not_loaded_or_evaluated",
    ]
    assert all(value in source for value in required)


def test_hierarchical_bootstrap_respects_generator_model_and_user_levels():
    rows = []
    for task in ["repeat_allowed", "unseen_only"]:
        for user in ["u1", "u2"]:
            for model_seed in [11, 12]:
                rows.append({
                    "task": task, "cohort": "orders_1_5", "query_id": user,
                    "source": "Real", "generator_seed": None,
                    "model_seed": model_seed, "recall_at_10": .5,
                    "ndcg_at_10": .5, "hit_rate_at_10": .5,
                })
                for generator_seed in [1, 2]:
                    for source, value in [("G1", .1), ("G2", .2), ("G3-U2S", .4)]:
                        rows.append({
                            "task": task, "cohort": "orders_1_5", "query_id": user,
                            "source": source, "generator_seed": generator_seed,
                            "model_seed": model_seed, "recall_at_10": value,
                            "ndcg_at_10": value, "hit_rate_at_10": value,
                        })
    result = hierarchical_bootstrap(pd.DataFrame(rows), 7, 50)
    comparison = result[
        (result.task == "repeat_allowed") & (result.cohort == "all")
        & (result.metric == "ndcg_at_10")
        & (result.left_source == "G3-U2S") & (result.right_source == "G1")
    ].iloc[0]
    assert comparison.generator_seeds == 2
    assert comparison.model_seeds == 2
    assert comparison.ci95_lower > 0
    assert ((result.left_source == "G2") & (result.right_source == "G1")).any()
