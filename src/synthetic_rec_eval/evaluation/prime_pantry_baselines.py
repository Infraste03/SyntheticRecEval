from __future__ import annotations

import json
import math
from typing import Iterable

import numpy as np
import pandas as pd


METRIC_COLUMNS = ["recall_at_10", "ndcg_at_10", "hit_rate_at_10", "map_at_10"]


def positive_training_events(
    events: pd.DataFrame, train_end, threshold: float, catalog: set[str],
) -> pd.DataFrame:
    required = {"user_id", "item_id", "timestamp", "rating"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Training events missing columns: {sorted(missing)}")
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["rating"] = pd.to_numeric(frame.rating, errors="raise")
    end = pd.to_datetime(train_end, utc=True)
    if (frame.timestamp > end).any():
        raise ValueError("Training source contains an event after train_end")
    frame["item_id"] = frame.item_id.astype(str)
    positive = frame[(frame.rating >= float(threshold)) & frame.item_id.isin(catalog)].copy()
    if positive.empty:
        raise ValueError("Positive training source is empty")
    return positive


def popularity_scores(training: pd.DataFrame, catalog: Iterable[str]) -> pd.Series:
    index = pd.Index(sorted(map(str, catalog)), name="item_id")
    counts = training.item_id.astype(str).value_counts().astype(float)
    return counts.reindex(index, fill_value=0.0)


def time_decayed_popularity_scores(
    training: pd.DataFrame,
    catalog: Iterable[str],
    reference_time,
    half_life_days: float,
) -> pd.Series:
    if float(half_life_days) <= 0:
        raise ValueError("half_life_days must be positive")
    reference = pd.to_datetime(reference_time, utc=True)
    timestamps = pd.to_datetime(training.timestamp, utc=True)
    ages = (reference - timestamps).dt.total_seconds() / 86400.0
    if (ages < 0).any():
        raise ValueError("Time-decay training event occurs after reference_time")
    weights = np.exp2(-ages.to_numpy(float) / float(half_life_days))
    weighted = pd.Series(weights, index=training.index).groupby(
        training.item_id.astype(str)
    ).sum()
    index = pd.Index(sorted(map(str, catalog)), name="item_id")
    return weighted.reindex(index, fill_value=0.0)


def deterministic_ranking(scores: pd.Series) -> list[str]:
    frame = pd.DataFrame({
        "item_id": scores.index.astype(str),
        "score": pd.to_numeric(scores.to_numpy(), errors="raise"),
    })
    return frame.sort_values(
        ["score", "item_id"], ascending=[False, True], kind="stable"
    ).item_id.tolist()


def _parse_items(value: str) -> set[str]:
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("Serialized item set must be a JSON list")
    return set(map(str, parsed))


def _metrics(recommended: list[str], targets: set[str], k: int) -> dict[str, float]:
    if not targets:
        raise ValueError("Metrics require at least one target")
    ranked = recommended[:k]
    hits = [1 if item in targets else 0 for item in ranked]
    hit_count = int(sum(hits))
    recall = hit_count / len(targets)
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal_hits = min(len(targets), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    precisions = [
        sum(hits[: rank + 1]) / (rank + 1)
        for rank, hit in enumerate(hits) if hit
    ]
    average_precision = sum(precisions) / ideal_hits
    return {
        f"recall_at_{k}": recall,
        f"ndcg_at_{k}": dcg / idcg,
        f"hit_rate_at_{k}": float(hit_count > 0),
        f"map_at_{k}": average_precision,
    }


def real_seen_items(training: pd.DataFrame) -> dict[str, set[str]]:
    return {
        str(user_id): set(group.item_id.astype(str))
        for user_id, group in training.groupby("user_id", sort=False)
    }


def evaluate_baseline_queries(
    ranking: list[str],
    queries: pd.DataFrame,
    seen_by_user: dict[str, set[str]],
    task: str,
    k: int = 10,
) -> pd.DataFrame:
    if task not in {"repeat_allowed", "unseen_only"}:
        raise ValueError(f"Unsupported task: {task}")
    rows = []
    for query in queries.itertuples(index=False):
        if task == "repeat_allowed":
            targets = _parse_items(query.in_catalog_target_items)
            recommended = ranking[:k]
        else:
            targets = _parse_items(query.novel_target_items) & _parse_items(
                query.in_catalog_target_items
            )
            seen = seen_by_user.get(str(query.user_id), set())
            recommended = [item for item in ranking if item not in seen][:k]
        if not targets:
            continue
        metrics = _metrics(recommended, targets, k)
        rows.append({
            "query_id": query.query_id,
            "user_id": str(query.user_id),
            "cohort": query.cohort,
            "task": task,
            "target_count": len(targets),
            "recommended_items": json.dumps(recommended, separators=(",", ":")),
            **metrics,
        })
    return pd.DataFrame(rows)


def summarize_query_metrics(query_metrics: pd.DataFrame, k: int = 10) -> dict[str, float]:
    expected = [
        f"recall_at_{k}", f"ndcg_at_{k}", f"hit_rate_at_{k}", f"map_at_{k}"
    ]
    if query_metrics.empty:
        return {"queries": 0, **{metric: math.nan for metric in expected}}
    return {
        "queries": int(len(query_metrics)),
        **{metric: float(query_metrics[metric].mean()) for metric in expected},
    }


def select_time_decay(candidates: pd.DataFrame, k: int = 10) -> pd.Series:
    required = {"candidate_order", "half_life_days", f"ndcg_at_{k}", f"recall_at_{k}"}
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"Selection table missing columns: {sorted(missing)}")
    if candidates.empty:
        raise ValueError("Selection table is empty")
    ordered = candidates.sort_values(
        [f"ndcg_at_{k}", f"recall_at_{k}", "candidate_order"],
        ascending=[False, False, True], kind="stable",
    )
    return ordered.iloc[0]
