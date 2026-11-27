from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import pandas as pd


REQUIRED = {"user_id", "item_id", "timestamp", "order_id", "basket_id"}


def _prepare(events: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(events.columns)
    if missing:
        raise ValueError(f"Stress-test input missing columns: {sorted(missing)}")
    frame = events.copy()
    frame["user_id"] = frame.user_id.astype(str)
    frame["item_id"] = frame.item_id.astype(str)
    frame["order_id"] = frame.order_id.astype(str)
    frame["basket_id"] = frame.basket_id.astype(str)
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    if frame[list(REQUIRED)].isna().any().any():
        raise ValueError("Stress-test input contains null required values")
    integrity = frame.groupby("order_id").agg(
        users=("user_id", "nunique"), timestamps=("timestamp", "nunique")
    )
    if ((integrity.users != 1) | (integrity.timestamps != 1)).any():
        raise ValueError("Each order must have exactly one user and timestamp")
    if frame.duplicated(["order_id", "item_id"]).any():
        raise ValueError("Stress tests require unique order-item rows")
    return frame.reset_index(drop=True)


def _cyclic_permutation(length: int, rng: np.random.Generator) -> np.ndarray:
    if length <= 1:
        return np.arange(length)
    shift = int(rng.integers(1, length))
    return np.roll(rng.permutation(length), shift)


def decouple_user_basket_profiles(events: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Reassign complete baskets to same-size user/time slots.

    User activity, timestamps, basket sizes, item marginals, and the multiset of
    basket item sets are exact invariants. The user/time-to-basket association is
    removed without breaking real baskets into artificial fragments.
    """
    frame = _prepare(events)
    rng = np.random.default_rng(seed)
    orders = frame.groupby("order_id", sort=False).agg(
        basket_size=("item_id", "size"), user_id=("user_id", "first")
    ).reset_index()
    payload = {
        order_id: sorted(group.item_id.tolist())
        for order_id, group in frame.groupby("order_id", sort=False)
    }
    assignment: dict[str, str] = {}
    for _size, group in orders.groupby("basket_size", sort=True):
        ids = group.order_id.astype(str).tolist()
        if len(ids) == 1:
            assignment[ids[0]] = ids[0]
            continue
        # Select the cyclic offset that maximizes cross-user reassignment.
        base = rng.permutation(len(ids))
        best, best_score = None, -1
        users = dict(zip(group.order_id.astype(str), group.user_id.astype(str)))
        for shift in range(1, len(ids)):
            candidate = np.roll(base, shift)
            score = sum(users[ids[i]] != users[ids[int(candidate[i])]] for i in range(len(ids)))
            if score > best_score:
                best, best_score = candidate, score
        for index, target in enumerate(ids):
            assignment[target] = ids[int(best[index])]
    result = frame.copy()
    for order_id, indices in result.groupby("order_id", sort=False).groups.items():
        items = payload[assignment[str(order_id)]]
        ordered_indices = sorted(indices)
        if len(items) != len(ordered_indices):
            raise RuntimeError("Basket-size stratum assignment changed row count")
        result.loc[ordered_indices, "item_id"] = items
    return result


def permute_order_timestamps(events: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Permute complete-order timestamps globally while preserving their multiset."""
    frame = _prepare(events)
    rng = np.random.default_rng(seed)
    orders = frame.groupby("order_id", sort=False).timestamp.first()
    values = orders.to_numpy(copy=True)
    permutation = _cyclic_permutation(len(values), rng)
    mapping = dict(zip(orders.index.astype(str), values[permutation]))
    result = frame.copy()
    result["timestamp"] = result.order_id.map(mapping)
    result["timestamp"] = pd.to_datetime(result.timestamp, utc=True)
    return result


def rewire_basket_items(
    events: pd.DataFrame, seed: int, attempts_per_row: int = 10
) -> pd.DataFrame:
    """Randomize basket edges using within-user degree-preserving swaps.

    Restricting swaps to orders of the same user preserves the complete
    user-item frequency matrix in addition to global item marginals.
    """
    if attempts_per_row <= 0:
        raise ValueError("attempts_per_row must be positive")
    frame = _prepare(events)
    rng = np.random.default_rng(seed)
    items = frame.item_id.to_numpy(dtype=object, copy=True)
    orders = frame.order_id.to_numpy(dtype=object, copy=False)
    order_sets = {
        str(order): set(group.item_id.astype(str))
        for order, group in frame.groupby("order_id", sort=False)
    }
    for _user, user_group in frame.groupby("user_id", sort=False):
        indices = user_group.index.to_numpy(dtype=int)
        if user_group.order_id.nunique() < 2:
            continue
        for _ in range(attempts_per_row * len(indices)):
            left, right = rng.choice(indices, size=2, replace=False)
            if orders[left] == orders[right] or items[left] == items[right]:
                continue
            left_order, right_order = str(orders[left]), str(orders[right])
            left_item, right_item = str(items[left]), str(items[right])
            if right_item in order_sets[left_order] or left_item in order_sets[right_order]:
                continue
            order_sets[left_order].remove(left_item)
            order_sets[left_order].add(right_item)
            order_sets[right_order].remove(right_item)
            order_sets[right_order].add(left_item)
            items[left], items[right] = right_item, left_item
    result = frame.copy()
    result["item_id"] = items
    return result


def _basket_signatures(frame: pd.DataFrame) -> Counter:
    return Counter(
        tuple(sorted(group.item_id.astype(str)))
        for _, group in frame.groupby("order_id", sort=False)
    )


def _edge_set(frame: pd.DataFrame) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    for _, group in frame.groupby("order_id", sort=False):
        items = sorted(group.item_id.astype(str).unique())
        edges.update((items[i], items[j]) for i in range(len(items)) for j in range(i + 1, len(items)))
    return edges


def stress_invariants(
    original: pd.DataFrame, transformed: pd.DataFrame, mechanism: str
) -> dict[str, bool | float | int]:
    left, right = _prepare(original), _prepare(transformed)
    common = {
        "row_count_exact": len(left) == len(right),
        "order_ids_exact": Counter(left.order_id) == Counter(right.order_id),
        "user_order_counts_exact": (
            left.drop_duplicates("order_id").user_id.value_counts().sort_index().to_dict()
            == right.drop_duplicates("order_id").user_id.value_counts().sort_index().to_dict()
        ),
        "basket_sizes_exact": (
            left.groupby("order_id").size().sort_index().equals(
                right.groupby("order_id").size().sort_index()
            )
        ),
        "item_marginals_exact": Counter(left.item_id) == Counter(right.item_id),
        "order_integrity": bool(
            (right.groupby("order_id").user_id.nunique() == 1).all()
            and (right.groupby("order_id").timestamp.nunique() == 1).all()
        ),
        "unique_order_item": not right.duplicated(["order_id", "item_id"]).any(),
    }
    original_pairs = set(zip(left.order_id, left.item_id))
    transformed_pairs = set(zip(right.order_id, right.item_id))
    common["changed_order_item_fraction"] = 1 - len(
        original_pairs & transformed_pairs
    ) / len(original_pairs)
    left_edges, right_edges = _edge_set(left), _edge_set(right)
    common["edge_jaccard"] = (
        len(left_edges & right_edges) / len(left_edges | right_edges)
        if left_edges or right_edges else 1.0
    )
    if mechanism == "user_profile_decoupling":
        common["timestamp_by_order_exact"] = left.set_index("order_id").timestamp.to_dict() == right.set_index("order_id").timestamp.to_dict()
        common["basket_signature_multiset_exact"] = _basket_signatures(left) == _basket_signatures(right)
    elif mechanism == "temporal_permutation":
        common["order_item_pairs_exact"] = original_pairs == transformed_pairs
        common["global_timestamp_multiset_exact"] = Counter(left.drop_duplicates("order_id").timestamp) == Counter(right.drop_duplicates("order_id").timestamp)
        old = left.drop_duplicates("order_id").set_index("order_id").timestamp
        new = right.drop_duplicates("order_id").set_index("order_id").timestamp
        common["changed_order_timestamp_fraction"] = float((old != new).mean())
    elif mechanism == "basket_rewiring":
        common["user_by_order_exact"] = left.drop_duplicates("order_id").set_index("order_id").user_id.to_dict() == right.drop_duplicates("order_id").set_index("order_id").user_id.to_dict()
        common["timestamp_by_order_exact"] = left.drop_duplicates("order_id").set_index("order_id").timestamp.to_dict() == right.drop_duplicates("order_id").set_index("order_id").timestamp.to_dict()
        common["user_item_marginals_exact"] = (
            Counter(zip(left.user_id, left.item_id))
            == Counter(zip(right.user_id, right.item_id))
        )
    else:
        raise ValueError(f"Unknown stress mechanism: {mechanism}")
    return common


def derive_seed(base_seed: int, mechanism: str) -> int:
    digest = hashlib.sha256(f"{base_seed}|{mechanism}".encode()).digest()
    return int.from_bytes(digest[:4], "big")
