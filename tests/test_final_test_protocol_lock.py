from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def protocol():
    return yaml.safe_load(
        (ROOT / "configs/experiments/b2b_final_test_protocol.yaml").read_text(
            encoding="utf-8"
        )
    )


def test_primary_analysis_is_narrow_and_multiplicity_controlled():
    primary = protocol()["primary_analysis"]
    assert primary["population"] == "all_evaluable_real_users"
    assert primary["task"] == "repeat_allowed"
    assert primary["metrics"] == ["recall_at_10", "ndcg_at_10"]
    assert len(primary["contrasts"]) == 5
    assert primary["multiplicity"]["method"] == "holm"
    assert primary["uncertainty"]["method"] == "paired_hierarchical_bootstrap"


def test_test_is_forbidden_from_changing_frozen_models():
    config = protocol()
    assert config["temporal_protocol"]["test_may_not_fit_select_or_modify_any_model"]
    forbidden = set(config["post_opening_rules"]["forbidden"])
    assert "change_generator" in forbidden
    assert "change_model_hyperparameters" in forbidden
    assert "change_primary_metric_task_population_or_contrast" in forbidden


def test_expected_frozen_models_and_tags_are_declared():
    config = protocol()
    assert set(config["models"]["primary"]) == {
        "global_popularity", "recency_popularity", "basket_item_knn",
        "bpr_mf", "tifu_knn",
    }
    assert set(config["frozen_tags"]) == {
        "generators", "basket_item_knn", "bpr", "tifu_knn",
    }
