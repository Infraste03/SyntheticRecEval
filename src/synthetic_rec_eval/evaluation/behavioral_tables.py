from __future__ import annotations

import math

import numpy as np
import pandas as pd


COHORT_ORDER_BOUNDS: dict[str, tuple[int, int | None]] = {
    "all_users": (1, None),
    "orders_1_5": (1, 5),
    "orders_6_20": (6, 20),
    "orders_21_plus": (21, None),
}


def _safe_quantile(values: pd.Series, quantile: float) -> float:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return float(numeric.quantile(quantile)) if len(numeric) else math.nan


def _safe_spearman(left: pd.Series, right: pd.Series) -> float:
    aligned = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    if len(aligned) < 2 or aligned.left.nunique() < 2 or aligned.right.nunique() < 2:
        return math.nan
    return float(aligned.left.rank(method="average").corr(
        aligned.right.rank(method="average")
    ))


def _weighted_spearman(
    left: pd.Series, right: pd.Series, weights: pd.Series,
) -> float:
    aligned = pd.concat([
        left.rename("left"), right.rename("right"), weights.rename("weight")
    ], axis=1).dropna()
    aligned = aligned[aligned.weight > 0]
    if (
        len(aligned) < 2
        or aligned.left.nunique() < 2
        or aligned.right.nunique() < 2
    ):
        return math.nan
    left_rank = aligned.left.rank(method="average")
    right_rank = aligned.right.rank(method="average")
    weight = aligned.weight.astype(float)
    weight /= weight.sum()
    left_centered = left_rank - float(np.sum(weight * left_rank))
    right_centered = right_rank - float(np.sum(weight * right_rank))
    denominator = math.sqrt(
        float(np.sum(weight * left_centered ** 2))
        * float(np.sum(weight * right_centered ** 2))
    )
    if denominator == 0:
        return math.nan
    return float(np.sum(weight * left_centered * right_centered) / denominator)


def _gini(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or values.sum() <= 0:
        return math.nan
    ordered = np.sort(values)
    positions = np.arange(1, len(ordered) + 1, dtype=float)
    return float(
        (2.0 * np.sum(positions * ordered) / (len(ordered) * ordered.sum()))
        - (len(ordered) + 1.0) / len(ordered)
    )


def _js_divergence(left: pd.Series, right: pd.Series) -> float:
    index = left.index.union(right.index)
    p = left.reindex(index, fill_value=0).to_numpy(dtype=float)
    q = right.reindex(index, fill_value=0).to_numpy(dtype=float)
    if p.sum() <= 0 or q.sum() <= 0:
        return math.nan
    p, q = p / p.sum(), q / q.sum()
    midpoint = 0.5 * (p + q)
    p_mask, q_mask = p > 0, q > 0
    return float(0.5 * (
        np.sum(p[p_mask] * np.log2(p[p_mask] / midpoint[p_mask]))
        + np.sum(q[q_mask] * np.log2(q[q_mask] / midpoint[q_mask]))
    ))


def prepare_b2b_behavior(
    events: pd.DataFrame, cutoff: str | pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return unique order-item rows, order rows, and leakage-free user profiles."""
    required = {"order_id", "user_id", "item_id", "timestamp"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Missing B2B behavioral columns: {sorted(missing)}")
    pairs = events[list(required)].copy()
    pairs["timestamp"] = pd.to_datetime(pairs.timestamp, utc=True)
    end = pd.to_datetime(cutoff, utc=True)
    if (pairs.timestamp > end).any():
        raise ValueError("Behavioral table received events after the training cutoff")
    pairs = pairs.drop_duplicates(["order_id", "item_id"], keep="first")
    checks = pairs.groupby("order_id").agg(
        users=("user_id", "nunique"), dates=("timestamp", "nunique")
    )
    if ((checks.users != 1) | (checks.dates != 1)).any():
        raise ValueError("Each B2B order must map to exactly one user and timestamp")

    orders = pairs.groupby("order_id", as_index=False).agg(
        user_id=("user_id", "first"), timestamp=("timestamp", "first"),
        basket_size=("item_id", "nunique"),
    )
    first_item_date = pairs.groupby(["user_id", "item_id"]).timestamp.transform("min")
    pairs["is_repeat"] = pairs.timestamp > first_item_date
    order_profile = orders.groupby("user_id").agg(
        orders=("order_id", "nunique"), first_date=("timestamp", "min"),
        last_date=("timestamp", "max"), basket_mean=("basket_size", "mean"),
    )
    pair_profile = pairs.groupby("user_id").agg(
        interactions=("item_id", "size"), unique_items=("item_id", "nunique"),
        repeat_rate=("is_repeat", "mean"), repeats=("is_repeat", "sum"),
    )
    order_recency_days = (end - orders.timestamp).dt.days
    recent_90 = orders[order_recency_days <= 90].groupby("user_id").size()
    recent_365 = orders[order_recency_days <= 365].groupby("user_id").size()
    profile = order_profile.join(pair_profile)
    profile["history_span_days"] = (profile.last_date - profile.first_date).dt.days
    profile["recency_days"] = (end - profile.last_date).dt.days
    profile["orders_last_90_days"] = recent_90.reindex(profile.index, fill_value=0)
    profile["orders_last_365_days"] = recent_365.reindex(profile.index, fill_value=0)
    profile["has_repeat"] = profile.repeats > 0
    return pairs, orders, profile.reset_index()


def cohort_users(
    profiles: pd.DataFrame,
    bounds: dict[str, tuple[int, int | None]] = COHORT_ORDER_BOUNDS,
) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for label, (minimum, maximum) in bounds.items():
        selected = profiles.orders >= minimum
        if maximum is not None:
            selected &= profiles.orders <= maximum
        result[label] = set(profiles.loc[selected, "user_id"].astype(str))
    return result


def popularity_counts(
    pairs: pd.DataFrame, users: set[str], catalog: set[str],
) -> pd.Series:
    selected = pairs[pairs.user_id.astype(str).isin(users)]
    return selected.item_id.astype(str).value_counts().reindex(
        sorted(catalog), fill_value=0
    ).astype(float)


def behavioral_metrics_by_cohort(
    events: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    catalog: set[str] | None = None,
    bounds: dict[str, tuple[int, int | None]] = COHORT_ORDER_BOUNDS,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    pairs, orders, profiles = prepare_b2b_behavior(events, cutoff)
    fixed_catalog = catalog or set(pairs.item_id.astype(str))
    if not set(pairs.item_id.astype(str)).issubset(fixed_catalog):
        raise ValueError("Events contain items outside the fixed E2 catalog")
    user_groups = cohort_users(profiles, bounds)
    rows: list[dict[str, float | int | str]] = []
    popularity: dict[str, pd.Series] = {}

    for cohort, users in user_groups.items():
        selected_profiles = profiles[profiles.user_id.astype(str).isin(users)]
        selected_pairs = pairs[pairs.user_id.astype(str).isin(users)]
        selected_orders = orders[orders.user_id.astype(str).isin(users)]
        counts = popularity_counts(pairs, users, fixed_catalog)
        popularity[cohort] = counts
        positive = counts[counts > 0]
        total = float(counts.sum())

        def add(family: str, metric: str, value: float | int) -> None:
            rows.append({
                "cohort": cohort, "family": family, "metric": metric,
                "value": value, "users_in_cohort": int(len(selected_profiles)),
                "orders_in_cohort": int(len(selected_orders)),
                "interactions_in_cohort": int(len(selected_pairs)),
            })

        add("population", "users", len(selected_profiles))
        add("population", "orders", len(selected_orders))
        add("population", "interactions", len(selected_pairs))
        for column, prefix in [
            ("orders", "orders_per_user"),
            ("interactions", "interactions_per_user"),
            ("unique_items", "unique_items_per_user"),
            ("history_span_days", "history_span_days"),
            ("recency_days", "recency_days"),
            ("orders_last_365_days", "orders_last_365_days"),
        ]:
            series = selected_profiles[column]
            add("history" if "recency" not in prefix and "last_365" not in prefix else "recency",
                f"{prefix}_mean", float(series.mean()))
            add("history" if "recency" not in prefix and "last_365" not in prefix else "recency",
                f"{prefix}_median", float(series.median()))
            add("history" if "recency" not in prefix and "last_365" not in prefix else "recency",
                f"{prefix}_q25", _safe_quantile(series, 0.25))
            add("history" if "recency" not in prefix and "last_365" not in prefix else "recency",
                f"{prefix}_q75", _safe_quantile(series, 0.75))
        add("recency", "active_within_90_days_rate", float(
            (selected_profiles.orders_last_90_days > 0).mean()
        ))
        add("recency", "active_within_365_days_rate", float(
            (selected_profiles.orders_last_365_days > 0).mean()
        ))
        add("repeat", "aggregate_repeat_rate", float(selected_pairs.is_repeat.mean()))
        add("repeat", "mean_user_repeat_rate", float(selected_profiles.repeat_rate.mean()))
        add("repeat", "std_user_repeat_rate", float(selected_profiles.repeat_rate.std(ddof=0)))
        add("repeat", "users_with_repeat_rate", float(selected_profiles.has_repeat.mean()))

        add("popularity", "observed_catalog_rate", float((counts > 0).mean()))
        add("popularity", "item_popularity_mean", float(counts.mean()))
        add("popularity", "item_popularity_median", float(counts.median()))
        add("popularity", "item_popularity_gini", _gini(counts.to_numpy()))
        if total > 0 and len(counts) > 1:
            probabilities = positive.to_numpy(dtype=float) / total
            entropy = -float(np.sum(probabilities * np.log2(probabilities)))
            add("popularity", "item_popularity_normalized_entropy", entropy / math.log2(len(counts)))
            for fraction, name in [(0.01, "top_1pct_interaction_share"),
                                   (0.05, "top_5pct_interaction_share"),
                                   (0.10, "top_10pct_interaction_share")]:
                top_n = max(1, int(math.ceil(len(counts) * fraction)))
                add("popularity", name, float(counts.nlargest(top_n).sum() / total))
        else:
            add("popularity", "item_popularity_normalized_entropy", math.nan)
            for name in ["top_1pct_interaction_share", "top_5pct_interaction_share",
                         "top_10pct_interaction_share"]:
                add("popularity", name, math.nan)

    return pd.DataFrame(rows), popularity


def popularity_comparison_metrics(
    real: dict[str, pd.Series], synthetic: dict[str, pd.Series],
    top_fractions: tuple[float, ...] = (0.01, 0.05, 0.10),
    real_frequency_thresholds: tuple[int, ...] = (2, 5, 10),
) -> pd.DataFrame:
    rows = []
    if set(real) != set(synthetic):
        raise ValueError("Real and synthetic E2 popularity cohorts differ")
    for cohort in real:
        real_counts, synthetic_counts = real[cohort], synthetic[cohort]
        if not real_counts.index.equals(synthetic_counts.index):
            raise ValueError("Real and synthetic E2 popularity catalogs differ")
        rows.extend([
            {"cohort": cohort, "family": "popularity_comparison",
             "metric": "item_popularity_js_divergence",
             "value": _js_divergence(real_counts, synthetic_counts)},
            {"cohort": cohort, "family": "popularity_comparison",
             "metric": "item_popularity_spearman",
             "value": _safe_spearman(real_counts, synthetic_counts)},
            {"cohort": cohort, "family": "popularity_identity",
             "metric": "item_popularity_weighted_spearman",
             "value": _weighted_spearman(
                 real_counts, synthetic_counts, real_counts
             )},
        ])
        catalog_size = len(real_counts)
        real_order = real_counts.rename_axis("item_id").reset_index(
            name="count"
        ).sort_values(["count", "item_id"], ascending=[False, True])
        synthetic_order = synthetic_counts.rename_axis("item_id").reset_index(
            name="count"
        ).sort_values(["count", "item_id"], ascending=[False, True])
        for fraction in top_fractions:
            top_n = max(1, int(math.ceil(catalog_size * fraction)))
            # Stable item-id tie breaking makes the exact-k definition fully
            # reproducible when multiple tail items have equal frequency.
            real_top = set(real_order.head(top_n).item_id.astype(str))
            synthetic_top = set(synthetic_order.head(top_n).item_id.astype(str))
            percentage = int(round(100 * fraction))
            rows.append({
                "cohort": cohort, "family": "popularity_identity",
                "metric": f"top_{percentage}pct_item_overlap_rate",
                "value": len(real_top & synthetic_top) / top_n,
            })
        for threshold in real_frequency_thresholds:
            eligible = real_counts >= int(threshold)
            rows.append({
                "cohort": cohort, "family": "popularity_identity",
                "metric": f"item_popularity_spearman_real_freq_ge_{threshold}",
                "value": _safe_spearman(
                    real_counts[eligible], synthetic_counts[eligible]
                ),
            })
    return pd.DataFrame(rows)
