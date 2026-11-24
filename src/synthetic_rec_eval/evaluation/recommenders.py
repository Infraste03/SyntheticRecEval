from __future__ import annotations

import json
import math
from typing import Iterable

import numpy as np
import pandas as pd


def parse_item_set(value: str | Iterable[str]) -> set[str]:
    if isinstance(value, str):
        parsed = json.loads(value)
    else:
        parsed = value
    return {str(item) for item in parsed}


def deterministic_ranking(
    catalog: Iterable[str], scores: pd.Series | dict[str, float]
) -> list[str]:
    """Rank the complete catalog by score, breaking ties by string item ID."""
    items = sorted({str(item) for item in catalog})
    values = pd.Series(scores, dtype=float)
    values.index = values.index.astype(str)
    if values.index.duplicated().any():
        raise ValueError("Score vector contains duplicate item IDs")
    unknown = set(values.index) - set(items)
    if unknown:
        raise ValueError(f"Scores contain items outside the catalog: {sorted(unknown)[:5]}")
    aligned = values.reindex(items, fill_value=0.0)
    if not np.isfinite(aligned.to_numpy()).all():
        raise ValueError("Scores must be finite")
    return sorted(items, key=lambda item: (-float(aligned[item]), item))


def ranking_metrics(
    ranking: Iterable[str], target: set[str], cutoffs: Iterable[int] = (5, 10, 20)
) -> dict[str, float]:
    ranked = [str(item) for item in ranking]
    if len(ranked) != len(set(ranked)):
        raise ValueError("Ranking contains duplicate items")
    relevant = {str(item) for item in target}
    if not relevant:
        raise ValueError("Ranking metrics require at least one in-catalog target")
    result: dict[str, float] = {}
    for cutoff in sorted({int(value) for value in cutoffs}):
        if cutoff <= 0:
            raise ValueError("Metric cutoffs must be positive")
        top = ranked[:cutoff]
        hits = np.asarray([item in relevant for item in top], dtype=float)
        hit_count = float(hits.sum())
        result[f"recall_at_{cutoff}"] = hit_count / len(relevant)
        result[f"hit_rate_at_{cutoff}"] = float(hit_count > 0)
        discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
        dcg = float(np.sum(hits * discounts))
        ideal_length = min(len(relevant), cutoff)
        idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_length + 2))))
        result[f"ndcg_at_{cutoff}"] = dcg / idcg if idcg else 0.0
    ap_cutoff = 10
    top = ranked[:ap_cutoff]
    hits = np.asarray([item in relevant for item in top], dtype=float)
    precisions = np.cumsum(hits) / np.arange(1, len(top) + 1)
    denominator = min(len(relevant), ap_cutoff)
    result["map_at_10"] = float(np.sum(precisions * hits) / denominator)
    return result


def recall_for_subset(ranking: Iterable[str], target: set[str], cutoff: int) -> float:
    relevant = {str(item) for item in target}
    if not relevant:
        return math.nan
    return len(set(list(ranking)[:cutoff]) & relevant) / len(relevant)


def global_popularity_scores(events: pd.DataFrame) -> pd.Series:
    return events.item_id.astype(str).value_counts().astype(float)


def recency_popularity_scores(
    events: pd.DataFrame, cutoff, half_life_days: float
) -> pd.Series:
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    timestamp = pd.to_datetime(events.timestamp, utc=True)
    end = pd.to_datetime(cutoff, utc=True)
    if (timestamp > end).any():
        raise ValueError("Recency-Popularity received an event after its cutoff")
    age_days = (end - timestamp).dt.total_seconds() / 86400.0
    weights = np.power(0.5, age_days / float(half_life_days))
    return pd.Series(weights.to_numpy(), index=events.item_id.astype(str)).groupby(level=0).sum()


def personal_history_ranking(
    history: pd.DataFrame, catalog: Iterable[str],
    fallback_popularity: pd.Series | dict[str, float],
) -> list[str]:
    frame = history.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    statistics = frame.groupby(frame.item_id.astype(str)).agg(
        frequency=("item_id", "size"), last_timestamp=("timestamp", "max")
    )
    items = sorted({str(item) for item in catalog})
    fallback = pd.Series(fallback_popularity, dtype=float)
    fallback.index = fallback.index.astype(str)
    unknown = set(fallback.index) - set(items)
    if unknown:
        raise ValueError(
            f"Fallback popularity contains items outside the catalog: {sorted(unknown)[:5]}"
        )
    fallback = fallback.reindex(items, fill_value=0.0)

    def key(item: str) -> tuple:
        if item in statistics.index:
            # Every observed item precedes every fallback item.  Frequency and
            # recency then define the repeat-oriented personal ranking.
            return (
                0,
                -int(statistics.loc[item, "frequency"]),
                -int(statistics.loc[item, "last_timestamp"].value),
                item,
            )
        # Unseen items are backfilled by real-training popularity rather than an
        # arbitrary item-ID ordering.
        return (1, -float(fallback[item]), 0, item)

    return sorted(items, key=key)


def evaluate_ranking(
    ranking: list[str], query: pd.Series, history_items: set[str],
    catalog: set[str], real_popularity: pd.Series, cutoffs=(5, 10, 20),
) -> dict[str, float]:
    if len(ranking) != len(catalog) or set(ranking) != catalog:
        raise ValueError("Expected an exact full-catalog ranking")
    target = parse_item_set(query.in_catalog_target_items)
    if not target:
        raise ValueError("Query has no in-catalog target")
    metrics = ranking_metrics(ranking, target, cutoffs)
    repeat = target & history_items
    novel = target - history_items
    for cutoff in cutoffs:
        metrics[f"repeat_target_recall_at_{cutoff}"] = recall_for_subset(
            ranking, repeat, cutoff
        )
        metrics[f"novel_target_recall_at_{cutoff}"] = recall_for_subset(
            ranking, novel, cutoff
        )
    top10 = ranking[:10]
    metrics["average_recommended_item_popularity_at_10"] = float(
        real_popularity.reindex(top10, fill_value=0).mean()
    )
    return metrics
