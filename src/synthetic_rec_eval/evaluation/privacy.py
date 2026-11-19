from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd


PROFILE_FEATURES = [
    "orders", "interactions", "unique_items", "repeat_rate",
    "history_span_days", "recency_days", "basket_mean", "basket_median",
]


def b2b_user_profiles(events: pd.DataFrame, cutoff) -> pd.DataFrame:
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    pairs = frame[["user_id", "order_id", "item_id", "timestamp"]].drop_duplicates(
        ["order_id", "item_id"]
    )
    orders = pairs.groupby("order_id", as_index=False).agg(
        user_id=("user_id", "first"), timestamp=("timestamp", "first"),
        basket_size=("item_id", "nunique"),
    )
    first_item = pairs.groupby(["user_id", "item_id"]).timestamp.transform("min")
    pairs["repeat"] = pairs.timestamp > first_item
    profile = orders.groupby("user_id").agg(
        orders=("order_id", "nunique"), first_date=("timestamp", "min"),
        last_date=("timestamp", "max"), basket_mean=("basket_size", "mean"),
        basket_median=("basket_size", "median"),
    )
    item_stats = pairs.groupby("user_id").agg(
        interactions=("item_id", "size"), unique_items=("item_id", "nunique"),
        repeat_rate=("repeat", "mean"),
    )
    profile = profile.join(item_stats)
    profile["history_span_days"] = (profile.last_date - profile.first_date).dt.days
    profile["recency_days"] = (pd.to_datetime(cutoff, utc=True) - profile.last_date).dt.days
    return profile.reset_index()


def user_item_sets(events: pd.DataFrame) -> dict[str, set[str]]:
    unique = events[["user_id", "item_id"]].drop_duplicates()
    return {
        str(user): set(group.item_id.astype(str))
        for user, group in unique.groupby("user_id", sort=False)
    }


def max_jaccard(query: dict[str, set[str]], reference: dict[str, set[str]]) -> pd.Series:
    values = {}
    reference_values = list(reference.values())
    for key, left in query.items():
        values[key] = max(
            (len(left & right) / len(left | right) for right in reference_values if left | right),
            default=0.0,
        )
    return pd.Series(values, dtype=float)


def inverse_frequency_item_weights(
    reference: dict[str, set[str]],
) -> dict[str, float]:
    """Smoothed IDF weights learned from the released synthetic histories only."""
    document_count = len(reference)
    frequency: dict[str, int] = {}
    for items in reference.values():
        for item in items:
            frequency[item] = frequency.get(item, 0) + 1
    return {
        item: float(math.log((document_count + 1) / (count + 1)) + 1.0)
        for item, count in frequency.items()
    }


def max_weighted_jaccard(
    query: dict[str, set[str]],
    reference: dict[str, set[str]],
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Maximum rarity-weighted Jaccard similarity to a released history.

    When weights are omitted they are estimated exclusively from ``reference``.
    Items absent from the release receive the largest observed weight, reflecting
    their rarity without using membership labels or held-out real histories.
    """
    learned = weights or inverse_frequency_item_weights(reference)
    default_weight = max(learned.values(), default=1.0)
    reference_values = list(reference.values())
    values = {}
    for key, left in query.items():
        maximum = 0.0
        for right in reference_values:
            union = left | right
            if not union:
                continue
            numerator = sum(learned.get(item, default_weight) for item in left & right)
            denominator = sum(learned.get(item, default_weight) for item in union)
            maximum = max(maximum, numerator / denominator)
        values[key] = maximum
    return pd.Series(values, dtype=float)


def standardized_nearest_distances(
    query_profiles: pd.DataFrame, reference_profiles: pd.DataFrame,
    exclude_same_ids: bool = False,
) -> pd.Series:
    combined = pd.concat([
        query_profiles[PROFILE_FEATURES], reference_profiles[PROFILE_FEATURES]
    ], ignore_index=True).astype(float)
    center = combined.median()
    scale = combined.quantile(0.75) - combined.quantile(0.25)
    scale = scale.mask(scale == 0, combined.std(ddof=0)).replace(0, 1.0).fillna(1.0)
    query = (query_profiles[PROFILE_FEATURES].astype(float) - center) / scale
    reference = (reference_profiles[PROFILE_FEATURES].astype(float) - center) / scale
    distances = np.sqrt(((query.to_numpy()[:, None, :] - reference.to_numpy()[None, :, :]) ** 2).sum(axis=2))
    if exclude_same_ids:
        reference_index = {str(value): index for index, value in enumerate(reference_profiles.user_id)}
        for row, user_id in enumerate(query_profiles.user_id.astype(str)):
            column = reference_index.get(user_id)
            if column is not None:
                distances[row, column] = np.inf
    return pd.Series(distances.min(axis=1), index=query_profiles.user_id.astype(str), dtype=float)


def standardized_nearest_distance_ratios(
    query_profiles: pd.DataFrame, reference_profiles: pd.DataFrame,
) -> pd.Series:
    """Nearest/second-nearest standardized distance (NNDR) for each query."""
    if len(reference_profiles) < 2:
        raise ValueError("NNDR requires at least two reference profiles")
    combined = pd.concat([
        query_profiles[PROFILE_FEATURES], reference_profiles[PROFILE_FEATURES]
    ], ignore_index=True).astype(float)
    center = combined.median()
    scale = combined.quantile(0.75) - combined.quantile(0.25)
    scale = scale.mask(scale == 0, combined.std(ddof=0)).replace(0, 1.0).fillna(1.0)
    query = (query_profiles[PROFILE_FEATURES].astype(float) - center) / scale
    reference = (reference_profiles[PROFILE_FEATURES].astype(float) - center) / scale
    distances = np.sqrt(
        ((query.to_numpy()[:, None, :] - reference.to_numpy()[None, :, :]) ** 2).sum(axis=2)
    )
    nearest_two = np.partition(distances, kth=1, axis=1)[:, :2]
    nearest_two.sort(axis=1)
    denominator = nearest_two[:, 1]
    ratio = np.divide(
        nearest_two[:, 0], denominator,
        out=np.ones_like(denominator, dtype=float), where=denominator > 0,
    )
    ratio[(nearest_two[:, 0] == 0) & (denominator == 0)] = 1.0
    return pd.Series(ratio, index=query_profiles.user_id.astype(str), dtype=float)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives, negatives = labels.sum(), len(labels) - labels.sum()
    if positives == 0 or negatives == 0:
        return math.nan
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    rank_sum = ranks[labels == 1].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def basket_near_copy_summary(
    real_events: pd.DataFrame, synthetic_events: pd.DataFrame, max_baskets: int = 15000
) -> dict[str, float]:
    def baskets(events: pd.DataFrame) -> dict[str, set[str]]:
        unique = events[["order_id", "item_id"]].drop_duplicates()
        return {
            str(order): set(group.item_id.astype(str))
            for order, group in unique.groupby("order_id", sort=False) if len(group) >= 2
        }

    real = baskets(real_events)
    synthetic = baskets(synthetic_events)
    selected_ids = sorted(
        synthetic,
        key=lambda value: hashlib.sha256(value.encode()).digest(),
    )[:max_baskets]
    inverted: dict[str, set[str]] = {}
    item_frequency: dict[str, int] = {}
    for order_id, items in real.items():
        for item in items:
            inverted.setdefault(item, set()).add(order_id)
            item_frequency[item] = item_frequency.get(item, 0) + 1
    maxima = []
    sizes = []
    for order_id in selected_ids:
        items = synthetic[order_id]
        anchors = sorted(items, key=lambda item: item_frequency.get(item, 0))[:3]
        candidates: set[str] = set()
        for item in anchors:
            candidates.update(inverted.get(item, set()))
        maximum = max(
            (len(items & real[candidate]) / len(items | real[candidate]) for candidate in candidates),
            default=0.0,
        )
        maxima.append(maximum)
        sizes.append(len(items))
    values = pd.Series(maxima, dtype=float)
    result = {
        "sampled_baskets": float(len(values)),
        "nearest_basket_jaccard_median": float(values.median()),
        "nearest_basket_jaccard_q90": float(values.quantile(0.90)),
        "nearest_basket_jaccard_q95": float(values.quantile(0.95)),
        "nearest_basket_jaccard_max": float(values.max()),
        "nearest_basket_fraction_ge_0_50": float((values >= 0.50).mean()),
        "nearest_basket_fraction_ge_0_80": float((values >= 0.80).mean()),
        "nearest_basket_fraction_ge_0_95": float((values >= 0.95).mean()),
    }
    size_series = pd.Series(sizes, dtype=int)
    strata = {
        "size_2_3": size_series.between(2, 3),
        "size_4_10": size_series.between(4, 10),
        "size_11_plus": size_series >= 11,
    }
    for label, mask in strata.items():
        subset = values[mask]
        result[f"sampled_baskets_{label}"] = float(len(subset))
        result[f"nearest_basket_jaccard_q95_{label}"] = (
            float(subset.quantile(0.95)) if len(subset) else math.nan
        )
        for threshold, suffix in ((0.50, "0_50"), (0.80, "0_80"), (0.95, "0_95")):
            result[f"nearest_basket_fraction_ge_{suffix}_{label}"] = (
                float((subset >= threshold).mean()) if len(subset) else math.nan
            )
    return result
