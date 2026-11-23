from __future__ import annotations

from itertools import combinations
import math

import pandas as pd


Pair = tuple[str, str]


def _pair(left: str, right: str) -> Pair:
    return (left, right) if left < right else (right, left)


def fit_known_pairs_by_user_support(
    events: pd.DataFrame,
) -> tuple[dict[int, set[Pair]], set[str]]:
    """Fit unordered co-basket pairs with one- and two-user support.

    Support is counted across distinct users, not across orders. The compact state
    stores the first supporting user and promotes a pair once another user is seen.
    """
    unique = events[["order_id", "user_id", "item_id"]].drop_duplicates(
        ["order_id", "item_id"]
    )
    state: dict[Pair, str | None] = {}
    for _order_id, group in unique.groupby("order_id", sort=False):
        users = group.user_id.dropna().astype(str).unique()
        if len(users) != 1:
            raise ValueError("Each order must belong to exactly one user")
        user = users[0]
        items = sorted(group.item_id.dropna().astype(str).unique())
        for left, right in combinations(items, 2):
            pair = _pair(left, right)
            if pair not in state:
                state[pair] = user
            elif state[pair] is not None and state[pair] != user:
                state[pair] = None
    support_one = set(state)
    support_two = {pair for pair, first_user in state.items() if first_user is None}
    catalog = set(unique.item_id.dropna().astype(str))
    return {1: support_one, 2: support_two}, catalog


def basket_known_pair_metrics(
    events: pd.DataFrame,
    known_pairs: set[Pair],
    training_catalog: set[str],
) -> dict[str, float | int]:
    """Measure whether baskets contain pairs learned only from real training."""
    unique = events[["order_id", "item_id"]].drop_duplicates(
        ["order_id", "item_id"]
    )
    baskets = 0
    multi_item_baskets = 0
    pair_eligible_baskets = 0
    hit_baskets = 0
    hit_pair_eligible_baskets = 0
    total_pairs = 0
    known_pair_occurrences = 0
    total_item_occurrences = 0
    catalog_item_occurrences = 0
    for _order_id, group in unique.groupby("order_id", sort=False):
        items = sorted(group.item_id.dropna().astype(str).unique())
        baskets += 1
        total_item_occurrences += len(items)
        catalog_item_occurrences += sum(item in training_catalog for item in items)
        if len(items) >= 2:
            multi_item_baskets += 1
        catalog_items = [item for item in items if item in training_catalog]
        eligible = len(catalog_items) >= 2
        pair_eligible_baskets += int(eligible)
        basket_pairs = [_pair(left, right) for left, right in combinations(items, 2)]
        hits = sum(pair in known_pairs for pair in basket_pairs)
        total_pairs += len(basket_pairs)
        known_pair_occurrences += hits
        has_hit = hits > 0
        hit_baskets += int(has_hit)
        hit_pair_eligible_baskets += int(eligible and has_hit)

    def rate(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else math.nan

    return {
        "baskets": baskets,
        "multi_item_baskets": multi_item_baskets,
        "pair_eligible_baskets": pair_eligible_baskets,
        "baskets_with_known_pair": hit_baskets,
        "pair_eligible_baskets_with_known_pair": hit_pair_eligible_baskets,
        "any_known_pair_rate_all_baskets": rate(hit_baskets, baskets),
        "any_known_pair_rate_multi_item": rate(hit_baskets, multi_item_baskets),
        "any_known_pair_rate_pair_eligible": rate(
            hit_pair_eligible_baskets, pair_eligible_baskets
        ),
        "observed_pair_occurrences": total_pairs,
        "known_pair_occurrences": known_pair_occurrences,
        "known_pair_occurrence_rate": rate(known_pair_occurrences, total_pairs),
        "item_occurrences": total_item_occurrences,
        "training_catalog_item_occurrences": catalog_item_occurrences,
        "training_catalog_item_rate": rate(
            catalog_item_occurrences, total_item_occurrences
        ),
    }


def basket_known_pair_metrics_by_size(
    events: pd.DataFrame,
    known_pairs: set[Pair],
    training_catalog: set[str],
    strata: dict[str, tuple[int, int | None]],
) -> dict[str, dict[str, float | int]]:
    """Apply the same pair metrics within predeclared basket-size strata."""
    unique = events[["order_id", "item_id"]].drop_duplicates(
        ["order_id", "item_id"]
    )
    sizes = unique.groupby("order_id").item_id.nunique()
    result = {}
    for label, (minimum, maximum) in strata.items():
        if minimum < 2:
            raise ValueError("E1 basket-size strata must contain multi-item baskets")
        mask = sizes >= int(minimum)
        if maximum is not None:
            mask &= sizes <= int(maximum)
        order_ids = set(sizes[mask].index)
        result[label] = basket_known_pair_metrics(
            unique[unique.order_id.isin(order_ids)], known_pairs, training_catalog
        )
    return result

