import numpy as np
import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.tifu_knn import (
    fit_tifu_knn, temporal_profile, tifu_score_components, tifu_scores,
)


def events():
    return pd.DataFrame([
        ("u1", "o1", "a", "2020-01-01"),
        ("u1", "o1", "b", "2020-01-01"),
        ("u1", "o2", "b", "2020-01-02"),
        ("u2", "o3", "c", "2020-01-01"),
        ("u2", "o4", "c", "2020-01-03"),
    ], columns=["user_id", "order_id", "item_id", "timestamp"])


def test_temporal_profile_preserves_baskets_and_weights_recency():
    frame = events().query("user_id == 'u1'")
    profile = temporal_profile(frame, ["a", "b", "c"], 2, 0.5, 0.5)
    assert profile[1] > profile[0] > 0
    assert profile[2] == 0
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    assert np.array_equal(profile, temporal_profile(duplicate, ["a", "b", "c"], 2, 0.5, 0.5))


def test_query_history_must_be_strictly_pre_query():
    with pytest.raises(ValueError, match="strictly pre-query"):
        temporal_profile(events().query("user_id == 'u1'"), ["a", "b", "c"], 2, .5, .5, "2020-01-02")


def test_fit_and_fold_in_do_not_require_user_identity_mapping():
    model = fit_tifu_knn(events(), ["a", "b", "c"], 2, .5, .5)
    real_history = pd.DataFrame([
        ("real-x", "q1", "c", "2019-12-30"),
    ], columns=["user_id", "order_id", "item_id", "timestamp"])
    scores, neighbors = tifu_scores(model, real_history, "2020-01-05", 1, .3)
    assert neighbors == ("u2",)
    assert scores["c"] > scores["a"]


def test_self_neighbor_is_excluded_for_real_training_pool():
    model = fit_tifu_knn(events(), ["a", "b", "c"], 2, .5, .5)
    history = events().query("user_id == 'u1'")
    _, neighbors = tifu_scores(model, history, "2020-01-05", 2, .5, exclude_user_id="u1")
    assert "u1" not in neighbors


def test_score_decomposition_reconstructs_blended_scores():
    model = fit_tifu_knn(events(), ["a", "b", "c"], 2, .5, .5)
    history = events().query("user_id == 'u1'")
    personal, collaborative, ids = tifu_score_components(
        model, history, "2020-01-05", 1, exclude_user_id="u1"
    )
    scores, score_ids = tifu_scores(
        model, history, "2020-01-05", 1, .7, exclude_user_id="u1"
    )
    assert ids == score_ids
    assert np.allclose(scores.to_numpy(), .7 * personal + .3 * collaborative)


def test_personal_weight_bounds_are_enforced():
    model = fit_tifu_knn(events(), ["a", "b", "c"], 2, .5, .5)
    with pytest.raises(ValueError, match="personal_weight"):
        tifu_scores(model, events().query("user_id == 'u1'"), "2020-01-05", 1, 1.1)


@pytest.mark.parametrize("kwargs", [
    {"group_size": 0, "within_group_decay": .5, "across_group_decay": .5},
    {"group_size": 2, "within_group_decay": 0, "across_group_decay": .5},
    {"group_size": 2, "within_group_decay": .5, "across_group_decay": 1.1},
])
def test_invalid_temporal_parameters_fail(kwargs):
    with pytest.raises(ValueError):
        temporal_profile(events(), ["a", "b", "c"], **kwargs)
