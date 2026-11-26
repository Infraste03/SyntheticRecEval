from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import math

import pandas as pd


@dataclass(frozen=True)
class ItemCointeractionStatistics:
    item_user_support: dict[str, int]
    pair_user_support: dict[tuple[str, str], int]
    popularity: dict[str, int]


@dataclass(frozen=True)
class ItemKNNModel:
    neighbors: dict[str, tuple[tuple[str, float], ...]]
    popularity: dict[str, int]
    catalog: tuple[str, ...]
    popularity_ranking: tuple[str, ...]
    k: int
    shrinkage: float
    minimum_support: int


def fit_cointeraction_statistics(training: pd.DataFrame) -> ItemCointeractionStatistics:
    required = {"user_id", "item_id"}
    missing = required - set(training.columns)
    if missing:
        raise ValueError(f"Item-kNN training missing columns: {sorted(missing)}")
    binary = training[["user_id", "item_id"]].astype(str).drop_duplicates()
    item_support = Counter(binary.item_id)
    popularity = Counter(training.item_id.astype(str))
    pair_support: Counter = Counter()
    for items in binary.groupby("user_id").item_id:
        unique = sorted(set(items[1]))
        pair_support.update(combinations(unique, 2))
    return ItemCointeractionStatistics(
        dict(item_support), dict(pair_support), dict(popularity)
    )


def build_item_knn(
    statistics: ItemCointeractionStatistics,
    catalog: set[str],
    k: int,
    shrinkage: float,
    minimum_support: int = 2,
) -> ItemKNNModel:
    if k <= 0 or shrinkage < 0 or minimum_support < 1:
        raise ValueError("Invalid Item-kNN hyperparameters")
    adjacency: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (left, right), support in statistics.pair_user_support.items():
        if support < minimum_support or left not in catalog or right not in catalog:
            continue
        denominator = math.sqrt(
            statistics.item_user_support[left] * statistics.item_user_support[right]
        )
        cosine = support / denominator
        similarity = cosine * support / (support + float(shrinkage))
        adjacency[left].append((right, similarity))
        adjacency[right].append((left, similarity))
    neighbors = {
        item: tuple(sorted(values, key=lambda x: (-x[1], x[0]))[:k])
        for item, values in adjacency.items()
    }
    catalog_order = tuple(sorted(catalog))
    popularity_ranking = tuple(sorted(
        catalog_order,
        key=lambda item: (-statistics.popularity.get(item, 0), item),
    ))
    return ItemKNNModel(
        neighbors=neighbors,
        popularity=statistics.popularity,
        catalog=catalog_order, popularity_ranking=popularity_ranking,
        k=int(k), shrinkage=float(shrinkage), minimum_support=int(minimum_support),
    )


def rank_item_knn(model: ItemKNNModel, history: set[str], unseen_only: bool) -> list[str]:
    return recommend_item_knn(model, history, unseen_only, len(model.catalog))


def recommend_item_knn(
    model: ItemKNNModel, history: set[str], unseen_only: bool, k: int,
) -> list[str]:
    scores: defaultdict[str, float] = defaultdict(float)
    for item in history:
        for candidate, similarity in model.neighbors.get(item, ()):
            scores[candidate] += similarity
    scored = [
        item for item in scores if not unseen_only or item not in history
    ]
    ranked = sorted(
        scored,
        key=lambda item: (-scores[item], -model.popularity.get(item, 0), item),
    )
    if len(ranked) < k:
        selected = set(ranked)
        ranked.extend(
            item for item in model.popularity_ranking
            if item not in selected and (not unseen_only or item not in history)
        )
    return ranked[:k]


def _items(value: str) -> set[str]:
    return set(map(str, json.loads(value)))


def _metrics(ranking: list[str], targets: set[str], k: int) -> dict[str, float]:
    top = ranking[:k]
    hits = [int(item in targets) for item in top]
    count = sum(hits)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(targets), k)))
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    precisions = [sum(hits[:i + 1]) / (i + 1) for i, hit in enumerate(hits) if hit]
    return {
        f"recall_at_{k}": count / len(targets),
        f"ndcg_at_{k}": dcg / idcg,
        f"hit_rate_at_{k}": float(count > 0),
        f"map_at_{k}": sum(precisions) / min(len(targets), k),
    }


def evaluate_item_knn(
    model: ItemKNNModel,
    queries: pd.DataFrame,
    history_by_user: dict[str, set[str]],
    task: str,
    k: int = 10,
) -> pd.DataFrame:
    if task not in {"repeat_allowed", "unseen_only"}:
        raise ValueError(f"Unsupported task: {task}")
    rows = []
    for query in queries.itertuples(index=False):
        history = history_by_user.get(str(query.user_id), set())
        in_catalog = _items(query.in_catalog_target_items)
        targets = in_catalog if task == "repeat_allowed" else (
            in_catalog & _items(query.novel_target_items)
        )
        if not history or not targets:
            continue
        ranking = recommend_item_knn(model, history, task == "unseen_only", k)
        rows.append({
            "query_id": query.query_id, "user_id": str(query.user_id),
            "cohort": query.cohort, "task": task, "target_count": len(targets),
            "recommended_items": json.dumps(ranking[:k], separators=(",", ":")),
            **_metrics(ranking, targets, k),
        })
    return pd.DataFrame(rows)
