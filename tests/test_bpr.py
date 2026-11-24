import numpy as np
import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.bpr import (
    bpr_full_ranking, fold_in_user, fold_in_user_to_convergence,
    prepare_implicit_interactions,
    stable_query_seed, train_bpr,
)


def toy_events():
    return pd.DataFrame({
        "user_id": ["u1", "u1", "u1", "u2", "u2", "u3", "u3"],
        "item_id": ["a", "a", "b", "b", "c", "c", "d"],
    })


def test_implicit_preparation_is_binary_and_deterministic():
    first = prepare_implicit_interactions(toy_events(), ["a", "b", "c", "d", "e"])
    second = prepare_implicit_interactions(toy_events().sample(frac=1, random_state=2),
                                           ["e", "d", "c", "b", "a"])
    assert len(first.positive_users) == 6
    assert first.user_ids == second.user_ids
    assert first.item_ids == second.item_ids
    np.testing.assert_array_equal(first.positive_users, second.positive_users)
    np.testing.assert_array_equal(first.positive_items, second.positive_items)


def test_bpr_training_and_fold_in_are_exactly_reproducible():
    interactions = prepare_implicit_interactions(toy_events(), ["a", "b", "c", "d", "e"])
    kwargs = dict(embedding_size=8, learning_rate=.03, regularization=.001,
                  epochs=15, model_seed=41, batch_size=4)
    model_a, history_a = train_bpr(interactions, **kwargs)
    model_b, history_b = train_bpr(interactions, **kwargs)
    np.testing.assert_allclose(model_a.item_factors, model_b.item_factors)
    np.testing.assert_allclose(model_a.item_bias, model_b.item_bias)
    pd.testing.assert_frame_equal(history_a, history_b)
    seed = stable_query_seed("q1", 41)
    vector_a = fold_in_user(model_a, ["a", "b"], 20, .05, .01, seed)
    vector_b = fold_in_user(model_a, ["a", "b"], 20, .05, .01, seed)
    np.testing.assert_allclose(vector_a, vector_b)


def test_fold_in_freezes_item_parameters_and_ranking_is_full_catalog():
    interactions = prepare_implicit_interactions(toy_events(), ["a", "b", "c", "d", "e"])
    model, _ = train_bpr(interactions, 4, .02, .001, 5, 7, batch_size=4)
    factors = model.item_factors.copy()
    bias = model.item_bias.copy()
    vector = fold_in_user(model, ["a"], 10, .05, .01, 9)
    np.testing.assert_array_equal(model.item_factors, factors)
    np.testing.assert_array_equal(model.item_bias, bias)
    ranking = bpr_full_ranking(model, vector)
    assert len(ranking) == len(set(ranking)) == 5
    unseen = bpr_full_ranking(model, vector, excluded_items={"a", "b"})
    assert set(unseen[:3]).isdisjoint({"a", "b"})


def test_invalid_catalog_and_fold_in_fail_loudly():
    with pytest.raises(ValueError, match="out-of-catalog"):
        prepare_implicit_interactions(toy_events(), ["a"])
    interactions = prepare_implicit_interactions(toy_events(), ["a", "b", "c", "d", "e"])
    model, _ = train_bpr(interactions, 4, .02, .001, 2, 7, batch_size=4)
    with pytest.raises(ValueError, match="at least one"):
        fold_in_user(model, ["unknown"], 2, .1, .1, 1)


def test_training_rejects_impossible_negative_sampling():
    dense = pd.DataFrame({"user_id": ["u"], "item_id": ["a"]})
    with pytest.raises(ValueError, match="entire catalog"):
        prepare_implicit_interactions(dense, ["a"])


def test_converged_fold_in_is_deterministic_descends_and_freezes_items():
    interactions = prepare_implicit_interactions(toy_events(), ["a", "b", "c", "d", "e"])
    model, _ = train_bpr(interactions, 8, .02, .001, 10, 17, batch_size=4)
    factors, bias = model.item_factors.copy(), model.item_bias.copy()
    first, diagnostics = fold_in_user_to_convergence(
        model, ["a", "b"], regularization=.1, seed=91,
        max_iterations=500, tolerance=1e-7,
    )
    second, repeated = fold_in_user_to_convergence(
        model, ["a", "b"], regularization=.1, seed=91,
        max_iterations=500, tolerance=1e-7,
    )
    np.testing.assert_allclose(first, second)
    assert diagnostics == repeated
    assert diagnostics.converged
    assert diagnostics.final_loss < diagnostics.initial_loss
    assert diagnostics.iterations <= 500
    np.testing.assert_array_equal(model.item_factors, factors)
    np.testing.assert_array_equal(model.item_bias, bias)


def test_converged_fold_in_validates_optimizer_parameters():
    interactions = prepare_implicit_interactions(toy_events(), ["a", "b", "c", "d", "e"])
    model, _ = train_bpr(interactions, 4, .02, .001, 2, 7, batch_size=4)
    with pytest.raises(ValueError, match="regularization"):
        fold_in_user_to_convergence(model, ["a"], 0, 1)
    with pytest.raises(ValueError, match="iteration limits"):
        fold_in_user_to_convergence(model, ["a"], .1, 1, max_iterations=5,
                                    min_iterations=10)
