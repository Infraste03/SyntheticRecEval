from __future__ import annotations

from collections import defaultdict
import hashlib
from typing import Callable

import numpy as np
import pandas as pd


NeighborModel = dict[str, tuple[np.ndarray, np.ndarray]]


def _deterministic_partners(
    items: list[str], focal_index: int, group_key: str, maximum: int
) -> list[str]:
    if len(items) <= 1:
        return []
    candidates = [item for index, item in enumerate(items) if index != focal_index]
    if len(candidates) <= maximum:
        return candidates
    payload = f"{group_key}|{items[focal_index]}".encode()
    start = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % len(candidates)
    return [candidates[(start + offset) % len(candidates)] for offset in range(maximum)]


def _finalize_neighbors(
    counts: dict[str, dict[str, float]], top_k: int
) -> NeighborModel:
    model: NeighborModel = {}
    for item, neighbors in counts.items():
        ranked = sorted(neighbors.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
        if not ranked:
            continue
        values = np.array([pair[0] for pair in ranked], dtype=object)
        weights = np.array([pair[1] for pair in ranked], dtype=float)
        model[item] = (values, weights / weights.sum())
    return model


def fit_basket_neighbors(
    events: pd.DataFrame, max_partners_per_item: int = 10, top_k: int = 50,
    min_user_support: int = 1,
) -> NeighborModel:
    if min_user_support < 1:
        raise ValueError("min_user_support must be positive")
    if min_user_support > 1 and "user_id" not in events.columns:
        raise ValueError("user_id is required when min_user_support > 1")
    counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    user_support: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    columns = ["order_id", "item_id"] + (["user_id"] if "user_id" in events.columns else [])
    unique = events[columns].drop_duplicates(["order_id", "item_id"])
    for order_id, group in unique.groupby("order_id", sort=False):
        items = sorted(group.item_id.astype(str).tolist())
        user_id = str(group.user_id.iloc[0]) if "user_id" in group.columns else "__unknown__"
        for index, item in enumerate(items):
            partners = _deterministic_partners(
                items, index, str(order_id), max_partners_per_item
            )
            if not partners:
                continue
            weight = 1.0 / len(partners)
            for partner in partners:
                counts[item][partner] += weight
                user_support[item][partner].add(user_id)
    if min_user_support > 1:
        counts = {
            item: {
                partner: weight for partner, weight in neighbors.items()
                if len(user_support[item][partner]) >= min_user_support
            }
            for item, neighbors in counts.items()
        }
    return _finalize_neighbors(counts, top_k)


def fit_day_transition_neighbors(
    events: pd.DataFrame, max_partners_per_day: int = 10, top_k: int = 50
) -> NeighborModel:
    frame = events[["user_id", "item_id", "timestamp"]].copy()
    frame["date"] = pd.to_datetime(frame.timestamp, utc=True).dt.floor("D")
    days = frame.drop_duplicates(["user_id", "date", "item_id"]).sort_values(
        ["user_id", "date", "item_id"]
    ).groupby(["user_id", "date"], sort=False).item_id.apply(
        lambda values: sorted(map(str, values))
    ).reset_index(name="items")
    days["previous_items"] = days.groupby("user_id", sort=False).items.shift()
    transitions = days[days.previous_items.notna()]
    counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in transitions.itertuples(index=False):
        previous, current = row.previous_items, row.items
        for item in previous:
            partners = current
            if len(partners) > max_partners_per_day:
                key = f"{row.user_id}|{row.date}|{item}"
                start = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % len(partners)
                partners = [
                    partners[(start + offset) % len(partners)]
                    for offset in range(max_partners_per_day)
                ]
            if not partners:
                continue
            weight = 1.0 / len(partners)
            for partner in partners:
                counts[item][partner] += weight
    return _finalize_neighbors(counts, top_k)


def choose_structural_neighbor(
    rng: np.random.Generator,
    model: NeighborModel,
    context_items: set[str],
    allowed: Callable[[str], bool],
) -> str | None:
    scores: dict[str, float] = defaultdict(float)
    for context in context_items:
        entry = model.get(context)
        if entry is None:
            continue
        values, weights = entry
        for value, weight in zip(values, weights):
            candidate = str(value)
            if allowed(candidate):
                scores[candidate] += float(weight)
    if not scores:
        return None
    values = np.array(sorted(scores), dtype=object)
    weights = np.array([scores[str(value)] for value in values], dtype=float)
    return str(rng.choice(values, p=weights / weights.sum()))


def choose_coherent_basket_neighbor(
    rng: np.random.Generator,
    model: NeighborModel,
    context_items: set[str],
    allowed: Callable[[str], bool],
    coherence_strength: float = 1.5,
    candidate_multiplier: Callable[[str], float] | None = None,
) -> str | None:
    """Choose an item supported by several current basket items.

    Raw edge weights retain conditional co-occurrence strength, while the
    exponential support term favours dense basket structure over a loose
    nearest-neighbour chain.  No complete training basket is sampled.
    """
    scores: dict[str, float] = defaultdict(float)
    supports: dict[str, int] = defaultdict(int)
    for context in context_items:
        entry = model.get(context)
        if entry is None:
            continue
        values, weights = entry
        for value, weight in zip(values, weights):
            candidate = str(value)
            if allowed(candidate):
                scores[candidate] += float(weight)
                supports[candidate] += 1
    if not scores:
        return None
    values = np.array(sorted(scores), dtype=object)
    support_values = np.array([supports[str(value)] for value in values], dtype=float)
    edge_values = np.array([scores[str(value)] for value in values], dtype=float)
    support_values -= support_values.max()
    weights = edge_values * np.exp(float(coherence_strength) * support_values)
    if candidate_multiplier is not None:
        marginal = np.array([
            max(float(candidate_multiplier(str(value))), 0.0) for value in values
        ])
        weights *= marginal
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        return None
    return str(rng.choice(values, p=weights / weights.sum()))


class WeightedCountSampler:
    """Fenwick-tree sampler supporting exact global marginals and O(log n) updates."""

    def __init__(self, values: np.ndarray, counts: np.ndarray) -> None:
        self.values = values.astype(str)
        self.counts = counts.astype(np.int64).copy()
        self.index = {value: i for i, value in enumerate(self.values)}
        self.tree = np.zeros(len(self.counts) + 1, dtype=np.int64)
        for index, count in enumerate(self.counts):
            self._add(index, int(count))

    def _add(self, index: int, delta: int) -> None:
        cursor = index + 1
        while cursor < len(self.tree):
            self.tree[cursor] += delta
            cursor += cursor & -cursor

    @property
    def total(self) -> int:
        return int(self.tree[-1] if len(self.tree) == 2 else self._prefix(len(self.counts) - 1))

    def _prefix(self, index: int) -> int:
        total, cursor = 0, index + 1
        while cursor > 0:
            total += int(self.tree[cursor])
            cursor -= cursor & -cursor
        return total

    def remaining(self, value: str) -> int:
        index = self.index.get(str(value))
        return int(self.counts[index]) if index is not None else 0

    def take(self, value: str) -> str:
        index = self.index[str(value)]
        if self.counts[index] <= 0:
            raise ValueError(f"No remaining occurrences for {value}")
        self.counts[index] -= 1
        self._add(index, -1)
        return str(value)

    def draw(self, rng: np.random.Generator) -> str:
        total = self._prefix(len(self.counts) - 1)
        if total <= 0:
            raise ValueError("Cannot draw from an empty sampler")
        target = int(rng.integers(total)) + 1
        index, bit = 0, 1 << (len(self.counts).bit_length() - 1)
        while bit:
            nxt = index + bit
            if nxt < len(self.tree) and self.tree[nxt] < target:
                index = nxt
                target -= int(self.tree[nxt])
            bit >>= 1
        return self.take(str(self.values[index]))

