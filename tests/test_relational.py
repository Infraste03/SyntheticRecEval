import numpy as np
import pandas as pd

from synthetic_rec_eval.evaluation import (
    basket_any_neighbor_hit_rate, basket_exact_copy_rate,
    basket_exact_copy_rate_by_size, basket_neighbor_hit_rate,
    basket_neighbor_hit_rate_by_size, basket_order_mean_neighbor_hit_rate,
    fitted_neighbor_topk_macro_recall, neighbor_model_diagnostics,
)
from synthetic_rec_eval.generators.structure import (
    choose_coherent_basket_neighbor, fit_basket_neighbors,
)


def test_basket_relational_metrics_distinguish_global_and_order_weighting():
    reference = pd.DataFrame({
        "order_id": ["o1", "o1", "o2", "o2"],
        "item_id": ["a", "b", "c", "d"],
    })
    model = fit_basket_neighbors(reference)
    candidate = pd.DataFrame({
        "order_id": ["s1", "s1", "s2", "s2"],
        "item_id": ["a", "b", "a", "c"],
    })
    assert basket_neighbor_hit_rate(candidate, model) == 0.5
    assert basket_order_mean_neighbor_hit_rate(candidate, model) == 0.5
    assert basket_any_neighbor_hit_rate(candidate, model) == 0.5
    assert fitted_neighbor_topk_macro_recall(model, reference) == 1.0
    assert basket_exact_copy_rate(reference, candidate) == 0.5
    assert basket_exact_copy_rate_by_size(reference, candidate)["size_2"] == 0.5


def test_basket_size_diagnostics_keep_strata_separate():
    rows = []
    for order_id, items in {
        "small": ["a", "b"],
        "medium": ["c", "d", "e", "f"],
        "large": [str(index) for index in range(11)],
    }.items():
        rows.extend((order_id, item) for item in items)
    events = pd.DataFrame(rows, columns=["order_id", "item_id"])
    rates = basket_neighbor_hit_rate_by_size(events, fit_basket_neighbors(events))
    assert rates == {
        "small_2_3": 1.0, "medium_4_10": 1.0, "large_11_plus": 1.0
    }


def test_neighbor_model_diagnostics_are_one_for_identical_models():
    events = pd.DataFrame({
        "order_id": ["o1", "o1", "o2", "o2"],
        "item_id": ["a", "b", "a", "c"],
    })
    model = fit_basket_neighbors(events)
    diagnostics = neighbor_model_diagnostics(
        model, model, events.drop_duplicates().item_id.value_counts()
    )
    assert diagnostics["topk_macro_recall"] == 1.0
    assert diagnostics["topk_macro_precision"] == 1.0
    assert diagnostics["edge_mass_frequency_weighted_recall"] == 1.0


def test_basket_neighbors_can_filter_single_user_relations():
    events = pd.DataFrame({
        "order_id": ["o1", "o1", "o2", "o2", "o3", "o3"],
        "user_id": ["u1", "u1", "u2", "u2", "u1", "u1"],
        "item_id": ["a", "b", "a", "b", "a", "c"],
    })
    model = fit_basket_neighbors(events, min_user_support=2)
    assert set(model["a"][0]) == {"b"}
    assert "c" not in model


def test_coherent_neighbor_accepts_marginal_candidate_weights():
    model = {
        "a": (
            np.array(["b", "c"], dtype=object),
            np.array([0.5, 0.5], dtype=float),
        )
    }
    chosen = choose_coherent_basket_neighbor(
        np.random.default_rng(7), model, {"a"}, lambda _item: True,
        candidate_multiplier=lambda item: 0.0 if item == "b" else 1.0,
    )
    assert chosen == "c"
