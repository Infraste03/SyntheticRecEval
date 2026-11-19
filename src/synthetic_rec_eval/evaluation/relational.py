from __future__ import annotations

import hashlib
import pandas as pd

from synthetic_rec_eval.generators.structure import NeighborModel, fit_basket_neighbors


def _neighbor_sets(model: NeighborModel) -> dict[str, set[str]]:
    return {item: set(map(str, values)) for item, (values, _weights) in model.items()}


def _basket_neighbor_rates(
    events: pd.DataFrame, model: NeighborModel, max_partners_per_item: int = 10,
    max_orders: int = 5000,
) -> tuple[float, float, float]:
    neighbors = _neighbor_sets(model)
    unique = events[["order_id", "item_id"]].drop_duplicates()
    hits, total = 0, 0
    order_rates, orders_with_hit = [], []
    order_ids = unique.order_id.drop_duplicates().astype(str).tolist()
    if len(order_ids) > max_orders:
        order_ids = sorted(
            order_ids, key=lambda value: hashlib.sha256(value.encode()).digest()
        )[:max_orders]
        unique = unique[unique.order_id.astype(str).isin(set(order_ids))]
    for order_id, group in unique.groupby("order_id", sort=False):
        items = sorted(group.item_id.astype(str).tolist())
        order_hits, order_total = 0, 0
        for index, item in enumerate(items):
            candidates = [value for j, value in enumerate(items) if j != index]
            if len(candidates) > max_partners_per_item:
                key = f"{order_id}|{item}"
                start = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % len(candidates)
                candidates = [
                    candidates[(start + offset) % len(candidates)]
                    for offset in range(max_partners_per_item)
                ]
            known = neighbors.get(item, set())
            current_hits = sum(candidate in known for candidate in candidates)
            hits += current_hits
            total += len(candidates)
            order_hits += current_hits
            order_total += len(candidates)
        if order_total:
            order_rates.append(order_hits / order_total)
            orders_with_hit.append(float(order_hits > 0))
    return (
        hits / total if total else float("nan"),
        float(pd.Series(order_rates).mean()) if order_rates else float("nan"),
        float(pd.Series(orders_with_hit).mean()) if orders_with_hit else float("nan"),
    )


def basket_neighbor_hit_rate(
    events: pd.DataFrame, model: NeighborModel, max_partners_per_item: int = 10,
    max_orders: int = 5000,
) -> float:
    return _basket_neighbor_rates(
        events, model, max_partners_per_item, max_orders
    )[0]


def basket_order_mean_neighbor_hit_rate(
    events: pd.DataFrame, model: NeighborModel, max_partners_per_item: int = 10,
    max_orders: int = 5000,
) -> float:
    return _basket_neighbor_rates(
        events, model, max_partners_per_item, max_orders
    )[1]


def basket_any_neighbor_hit_rate(
    events: pd.DataFrame, model: NeighborModel, max_partners_per_item: int = 10,
    max_orders: int = 5000,
) -> float:
    return _basket_neighbor_rates(
        events, model, max_partners_per_item, max_orders
    )[2]


def basket_neighbor_hit_rate_by_size(
    events: pd.DataFrame, model: NeighborModel
) -> dict[str, float]:
    unique = events[["order_id", "item_id"]].drop_duplicates()
    sizes = unique.groupby("order_id").size()
    labels = {
        "small_2_3": sizes[(sizes >= 2) & (sizes <= 3)].index,
        "medium_4_10": sizes[(sizes >= 4) & (sizes <= 10)].index,
        "large_11_plus": sizes[sizes >= 11].index,
    }
    return {
        label: basket_neighbor_hit_rate(unique[unique.order_id.isin(order_ids)], model)
        for label, order_ids in labels.items()
    }


def neighbor_topk_macro_recall(
    reference: NeighborModel, candidate: NeighborModel
) -> float:
    recalls = []
    for item, (reference_values, _weights) in reference.items():
        expected = set(map(str, reference_values))
        candidate_entry = candidate.get(str(item))
        observed = (
            set(map(str, candidate_entry[0])) if candidate_entry is not None else set()
        )
        if expected:
            recalls.append(len(expected & observed) / len(expected))
    return float(pd.Series(recalls).mean()) if recalls else float("nan")


def neighbor_model_diagnostics(
    reference: NeighborModel, candidate: NeighborModel, item_support: pd.Series
) -> dict[str, float]:
    """Compare neighbor identities and retained reference edge mass."""
    support = item_support.copy()
    support.index = support.index.astype(str)
    rows = []
    for item, (reference_values, reference_weights) in reference.items():
        expected = list(map(str, reference_values))
        expected_set = set(expected)
        candidate_entry = candidate.get(str(item))
        observed = set(map(str, candidate_entry[0])) if candidate_entry is not None else set()
        if not expected:
            continue
        overlap = expected_set & observed
        retained_mass = sum(
            float(weight)
            for value, weight in zip(expected, reference_weights)
            if value in observed
        )
        rows.append({
            "support": float(support.get(str(item), 0.0)),
            "recall": len(overlap) / len(expected_set),
            "precision": len(overlap) / len(observed) if observed else 0.0,
            "edge_mass_recall": retained_mass,
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {}
    weight_sum = frame.support.sum()
    result = {
        "topk_macro_recall": float(frame.recall.mean()),
        "topk_macro_precision": float(frame.precision.mean()),
        "edge_mass_macro_recall": float(frame.edge_mass_recall.mean()),
        "topk_frequency_weighted_recall": float(
            (frame.recall * frame.support).sum() / weight_sum
        ) if weight_sum else float("nan"),
        "edge_mass_frequency_weighted_recall": float(
            (frame.edge_mass_recall * frame.support).sum() / weight_sum
        ) if weight_sum else float("nan"),
    }
    strata = {
        "rare_support_1_2": frame.support.between(1, 2),
        "medium_support_3_9": frame.support.between(3, 9),
        "frequent_support_10_plus": frame.support >= 10,
    }
    for label, mask in strata.items():
        result[f"topk_macro_recall_{label}"] = (
            float(frame.loc[mask, "recall"].mean()) if mask.any() else float("nan")
        )
    return result


def basket_exact_copy_rate(
    reference_events: pd.DataFrame, candidate_events: pd.DataFrame
) -> float:
    """Fraction of multi-item synthetic baskets exactly matching a real basket."""
    def signatures(events: pd.DataFrame) -> list[frozenset[str]]:
        unique = events[["order_id", "item_id"]].drop_duplicates()
        return [
            frozenset(group.item_id.astype(str))
            for _order_id, group in unique.groupby("order_id", sort=False)
            if len(group) >= 2
        ]

    reference = set(signatures(reference_events))
    candidate = signatures(candidate_events)
    return (
        sum(signature in reference for signature in candidate) / len(candidate)
        if candidate else float("nan")
    )


def basket_exact_copy_rate_by_size(
    reference_events: pd.DataFrame, candidate_events: pd.DataFrame
) -> dict[str, float]:
    def signatures_by_size(events: pd.DataFrame) -> dict[str, list[frozenset[str]]]:
        result = {"size_2": [], "size_3": [], "size_4_plus": []}
        unique = events[["order_id", "item_id"]].drop_duplicates()
        for _order_id, group in unique.groupby("order_id", sort=False):
            size = len(group)
            if size < 2:
                continue
            label = "size_2" if size == 2 else "size_3" if size == 3 else "size_4_plus"
            result[label].append(frozenset(group.item_id.astype(str)))
        return result

    reference = {
        label: set(values)
        for label, values in signatures_by_size(reference_events).items()
    }
    candidate = signatures_by_size(candidate_events)
    return {
        label: (
            sum(signature in reference[label] for signature in values) / len(values)
            if values else float("nan")
        )
        for label, values in candidate.items()
    }


def fitted_neighbor_topk_macro_recall(
    reference: NeighborModel, candidate_events: pd.DataFrame
) -> float:
    return neighbor_topk_macro_recall(reference, fit_basket_neighbors(candidate_events))


def transition_neighbor_hit_rate(
    events: pd.DataFrame, model: NeighborModel, max_partners_per_day: int = 10,
    max_users: int = 10000,
) -> float:
    neighbors = _neighbor_sets(model)
    frame = events[["user_id", "item_id", "timestamp"]].copy()
    frame["date"] = pd.to_datetime(frame.timestamp, utc=True).dt.floor("D")
    user_ids = frame.user_id.drop_duplicates().astype(str).tolist()
    if len(user_ids) > max_users:
        user_ids = sorted(
            user_ids, key=lambda value: hashlib.sha256(value.encode()).digest()
        )[:max_users]
        frame = frame[frame.user_id.astype(str).isin(set(user_ids))]
    days = frame.drop_duplicates(["user_id", "date", "item_id"]).sort_values(
        ["user_id", "date", "item_id"]
    ).groupby(["user_id", "date"], sort=False).item_id.apply(
        lambda values: sorted(map(str, values))
    ).reset_index(name="items")
    days["previous_items"] = days.groupby("user_id", sort=False).items.shift()
    transitions = days[days.previous_items.notna()]
    hits, total = 0, 0
    for row in transitions.itertuples(index=False):
        sampled_current = row.items[:max_partners_per_day]
        for item in row.previous_items:
            known = neighbors.get(item, set())
            hits += sum(candidate in known for candidate in sampled_current)
            total += len(sampled_current)
    return hits / total if total else float("nan")

