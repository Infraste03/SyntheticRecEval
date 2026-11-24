from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BasketItemKNN:
    """Top-k item neighbours learned from binary order co-occurrence."""

    neighbors: dict[str, tuple[tuple[str, float], ...]]
    basket_support: dict[str, int]
    neighbor_k: int
    shrinkage: float
    training_baskets: int
    observed_pairs: int


@dataclass(frozen=True)
class BasketPairStatistics:
    basket_support: dict[str, int]
    pair_support: dict[tuple[str, str], int]
    training_baskets: int


def basket_pair_statistics(events: pd.DataFrame) -> BasketPairStatistics:
    """Count each item and unordered pair at most once in each real order."""
    required = {"order_id", "user_id", "item_id", "timestamp"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Basket Item-kNN missing columns: {sorted(missing)}")
    frame = events[list(required)].copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    if frame.isna().any().any():
        raise ValueError("Basket Item-kNN received null required values")
    integrity = frame.groupby("order_id").agg(
        users=("user_id", "nunique"), timestamps=("timestamp", "nunique")
    )
    if ((integrity.users != 1) | (integrity.timestamps != 1)).any():
        raise ValueError("Each order_id must have exactly one user and timestamp")
    unique = frame.drop_duplicates(["order_id", "item_id"])
    item_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    baskets = 0
    for _, group in unique.groupby("order_id", sort=False):
        items = sorted(set(group.item_id.astype(str)))
        baskets += 1
        item_counts.update(items)
        pair_counts.update(combinations(items, 2))
    return BasketPairStatistics(dict(item_counts), dict(pair_counts), baskets)


def build_basket_item_knn(
    statistics: BasketPairStatistics, neighbor_k: int, shrinkage: float
) -> BasketItemKNN:
    if neighbor_k <= 0:
        raise ValueError("neighbor_k must be positive")
    if shrinkage < 0:
        raise ValueError("shrinkage must be non-negative")
    candidates: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (left, right), co_support in statistics.pair_support.items():
        denominator = math.sqrt(
            statistics.basket_support[left] * statistics.basket_support[right]
        )
        cosine = co_support / denominator
        reliability = co_support / (co_support + shrinkage) if shrinkage else 1.0
        similarity = cosine * reliability
        candidates[left].append((right, similarity))
        candidates[right].append((left, similarity))
    neighbors = {}
    for item, values in candidates.items():
        ranked = sorted(values, key=lambda pair: (-pair[1], pair[0]))[:neighbor_k]
        neighbors[item] = tuple((other, float(score)) for other, score in ranked)
    return BasketItemKNN(
        neighbors=neighbors,
        basket_support=statistics.basket_support,
        neighbor_k=int(neighbor_k),
        shrinkage=float(shrinkage),
        training_baskets=statistics.training_baskets,
        observed_pairs=len(statistics.pair_support),
    )


def item_knn_scores(
    model: BasketItemKNN,
    context_weights: dict[str, float],
) -> pd.Series:
    scores: dict[str, float] = defaultdict(float)
    for item, context_weight in context_weights.items():
        weight = float(context_weight)
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Context weights must be finite and non-negative")
        for neighbor, similarity in model.neighbors.get(str(item), ()):
            scores[neighbor] += weight * similarity
    return pd.Series(scores, dtype=float)


def item_knn_ranking(
    model: BasketItemKNN,
    context_weights: dict[str, float],
    catalog: Iterable[str],
    fallback_popularity: pd.Series | dict[str, float],
    excluded_items: Iterable[str] = (),
) -> tuple[list[str], int]:
    """Return a full deterministic ranking and the number of model candidates.

    Positive Item-kNN candidates always precede popularity fallback items.
    Excluded items are retained at the end so downstream full-catalog invariants
    remain checkable; they cannot enter a top-k list while enough items exist.
    """
    items = sorted({str(item) for item in catalog})
    item_set = set(items)
    excluded = {str(item) for item in excluded_items}
    if not excluded <= item_set:
        raise ValueError("Excluded items must belong to the catalog")
    popularity = pd.Series(fallback_popularity, dtype=float)
    popularity.index = popularity.index.astype(str)
    if set(popularity.index) - item_set:
        raise ValueError("Fallback popularity contains an out-of-catalog item")
    popularity = popularity.reindex(items, fill_value=0.0)
    scores = item_knn_scores(model, context_weights)
    if set(scores.index) - item_set:
        raise ValueError("Item-kNN produced an out-of-catalog candidate")
    positive = {item: float(value) for item, value in scores.items() if value > 0}

    def key(item: str) -> tuple:
        if item in excluded:
            return (2, 0.0, 0.0, item)
        if item in positive:
            return (0, -positive[item], -float(popularity[item]), item)
        return (1, 0.0, -float(popularity[item]), item)

    return sorted(items, key=key), len(positive.keys() - excluded)


def query_context_weights(
    history: pd.DataFrame,
    query_timestamp,
    query_baskets: int,
    half_life_days: float | None = None,
) -> dict[str, float]:
    if query_baskets <= 0:
        raise ValueError("query_baskets must be positive")
    required = {"order_id", "item_id", "timestamp"}
    if required - set(history.columns):
        raise ValueError("History lacks order_id, item_id or timestamp")
    frame = history.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    query_time = pd.to_datetime(query_timestamp, utc=True)
    if frame.empty or (frame.timestamp >= query_time).any():
        raise ValueError("Query history must be non-empty and strictly pre-query")
    order_times = (
        frame[["order_id", "timestamp"]].drop_duplicates()
        .sort_values(["timestamp", "order_id"], ascending=[False, True], kind="stable")
    )
    selected_orders = set(order_times.head(query_baskets).order_id.astype(str))
    selected = frame[frame.order_id.astype(str).isin(selected_orders)].drop_duplicates(
        ["order_id", "item_id"]
    )
    weights: dict[str, float] = defaultdict(float)
    for row in selected.itertuples(index=False):
        weight = 1.0
        if half_life_days is not None:
            if half_life_days <= 0:
                raise ValueError("half_life_days must be positive")
            age = (query_time - row.timestamp).total_seconds() / 86400.0
            weight = 0.5 ** (age / half_life_days)
        weights[str(row.item_id)] += weight
    return dict(weights)
