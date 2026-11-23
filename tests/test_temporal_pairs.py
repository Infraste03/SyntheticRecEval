import pandas as pd

from synthetic_rec_eval.evaluation.temporal_pairs import (
    basket_known_pair_metrics, basket_known_pair_metrics_by_size,
    fit_known_pairs_by_user_support,
)


def events_fixture():
    return pd.DataFrame({
        "order_id": ["o1", "o1", "o2", "o2", "o3", "o3"],
        "user_id": ["u1", "u1", "u1", "u1", "u2", "u2"],
        "item_id": ["a", "b", "a", "c", "a", "b"],
    })


def test_pair_support_counts_distinct_users_not_orders():
    pairs, catalog = fit_known_pairs_by_user_support(events_fixture())
    assert pairs[1] == {("a", "b"), ("a", "c")}
    assert pairs[2] == {("a", "b")}
    assert catalog == {"a", "b", "c"}


def test_basket_metrics_keep_all_multi_item_and_catalog_eligible_denominators():
    candidate = pd.DataFrame({
        "order_id": ["v1", "v1", "v2", "v2", "v3"],
        "item_id": ["a", "b", "a", "new", "a"],
    })
    metrics = basket_known_pair_metrics(
        candidate, {("a", "b")}, {"a", "b", "c"}
    )
    assert metrics["baskets"] == 3
    assert metrics["multi_item_baskets"] == 2
    assert metrics["pair_eligible_baskets"] == 1
    assert metrics["baskets_with_known_pair"] == 1
    assert metrics["any_known_pair_rate_multi_item"] == 0.5
    assert metrics["any_known_pair_rate_pair_eligible"] == 1.0


def test_basket_size_strata_use_disjoint_order_denominators():
    candidate = pd.DataFrame({
        "order_id": ["small"] * 2 + ["medium"] * 4 + ["large"] * 11,
        "item_id": (
            ["a", "b"]
            + ["a", "b", "c", "d"]
            + ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]
        ),
    })
    result = basket_known_pair_metrics_by_size(
        candidate, {("a", "b")}, set(candidate.item_id),
        {"small_2_3": (2, 3), "medium_4_10": (4, 10),
         "large_11_plus": (11, None)},
    )
    assert result["small_2_3"]["baskets"] == 1
    assert result["medium_4_10"]["baskets"] == 1
    assert result["large_11_plus"]["baskets"] == 1
    assert all(values["any_known_pair_rate_multi_item"] == 1.0
               for values in result.values())

