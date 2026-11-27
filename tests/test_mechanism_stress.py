import pandas as pd

from synthetic_rec_eval.evaluation.mechanism_stress import (
    decouple_user_basket_profiles, permute_order_timestamps,
    rewire_basket_items, stress_invariants,
)


def events():
    rows = []
    baskets = {
        "o1": ("u1", "2027-01-01", ["a", "b"]),
        "o2": ("u1", "2027-02-01", ["c", "d"]),
        "o3": ("u2", "2027-01-15", ["e", "f"]),
        "o4": ("u2", "2027-02-15", ["g", "h"]),
        "o5": ("u3", "2027-03-01", ["i", "j"]),
        "o6": ("u3", "2027-04-01", ["k", "l"]),
    }
    for order, (user, timestamp, items) in baskets.items():
        for item in items:
            rows.append({"user_id": user, "item_id": item, "timestamp": timestamp,
                         "order_id": order, "basket_id": order})
    return pd.DataFrame(rows)


def assert_common(checks):
    for key in ["row_count_exact", "order_ids_exact", "user_order_counts_exact",
                "basket_sizes_exact", "item_marginals_exact", "order_integrity",
                "unique_order_item"]:
        assert checks[key], key


def test_user_decoupling_preserves_complete_baskets_and_slots():
    original = events()
    transformed = decouple_user_basket_profiles(original, 11)
    checks = stress_invariants(original, transformed, "user_profile_decoupling")
    assert_common(checks)
    assert checks["timestamp_by_order_exact"]
    assert checks["basket_signature_multiset_exact"]
    assert checks["changed_order_item_fraction"] > 0


def test_temporal_permutation_preserves_baskets_and_timestamp_multiset():
    original = events()
    transformed = permute_order_timestamps(original, 12)
    checks = stress_invariants(original, transformed, "temporal_permutation")
    assert_common(checks)
    assert checks["order_item_pairs_exact"]
    assert checks["global_timestamp_multiset_exact"]
    assert checks["changed_order_timestamp_fraction"] > 0


def test_basket_rewiring_preserves_degrees_and_slots():
    original = events()
    transformed = rewire_basket_items(original, 13, attempts_per_row=20)
    checks = stress_invariants(original, transformed, "basket_rewiring")
    assert_common(checks)
    assert checks["user_by_order_exact"]
    assert checks["timestamp_by_order_exact"]
    assert checks["user_item_marginals_exact"]
    assert checks["changed_order_item_fraction"] > 0
    assert checks["edge_jaccard"] < 1


def test_transformations_are_exactly_reproducible():
    original = events()
    for transform in [decouple_user_basket_profiles, permute_order_timestamps]:
        assert transform(original, 99).equals(transform(original, 99))
    assert rewire_basket_items(original, 99, 5).equals(
        rewire_basket_items(original, 99, 5)
    )
