from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    aligned = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    # Spearman correlation is Pearson correlation of average ranks. Implementing
    # it directly avoids adding SciPy solely for this diagnostic.
    value = aligned.left.rank(method="average").corr(
        aligned.right.rank(method="average"), method="pearson"
    )
    return float(value) if not pd.isna(value) else math.nan


def _js_divergence(real: pd.Series, synthetic: pd.Series) -> float:
    index = real.index.union(synthetic.index)
    p = real.reindex(index, fill_value=0).to_numpy(dtype=float)
    q = synthetic.reindex(index, fill_value=0).to_numpy(dtype=float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    p_mask, q_mask = p > 0, q > 0
    left = np.sum(p[p_mask] * np.log2(p[p_mask] / m[p_mask]))
    right = np.sum(q[q_mask] * np.log2(q[q_mask] / m[q_mask]))
    return float(0.5 * (left + right))


def b2b_fidelity_metrics(events: pd.DataFrame, cutoff) -> dict[str, float]:
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    order_items = frame[["order_id", "user_id", "item_id", "timestamp"]].drop_duplicates(
        ["order_id", "item_id"]
    )
    orders = order_items.groupby("order_id", as_index=False).agg(
        user_id=("user_id", "first"), timestamp=("timestamp", "first"),
        basket_size=("item_id", "nunique"),
    )
    activity = orders.groupby("user_id").size().rename("activity")
    recency = (pd.to_datetime(cutoff, utc=True) - orders.groupby("user_id").timestamp.max()).dt.days
    first_date = order_items.groupby(["user_id", "item_id"])["timestamp"].transform("min")
    order_items["repeat"] = order_items.timestamp > first_date
    user_repeat = order_items.groupby("user_id").repeat.mean()
    gaps = order_items[["user_id", "item_id", "timestamp"]].drop_duplicates().sort_values(
        ["user_id", "item_id", "timestamp"]
    ).groupby(["user_id", "item_id"]).timestamp.diff().dt.days.dropna()
    return {
        "users": float(frame.user_id.nunique()),
        "items": float(frame.item_id.nunique()), "orders": float(orders.order_id.nunique()),
        "order_item_pairs": float(len(order_items)),
        "activity_mean": float(activity.mean()), "activity_median": float(activity.median()),
        "activity_std": float(activity.std(ddof=0)),
        "recency_mean_days": float(recency.mean()), "recency_median_days": float(recency.median()),
        "basket_size_mean": float(orders.basket_size.mean()),
        "basket_size_median": float(orders.basket_size.median()),
        "aggregate_repeat_rate": float(order_items.repeat.mean()),
        "mean_user_repeat_rate": float(user_repeat.mean()),
        "std_user_repeat_rate": float(user_repeat.std(ddof=0)),
        "median_repeat_interval_days": float(gaps.median()) if len(gaps) else math.nan,
        "repeat_interval_q10_days": float(gaps.quantile(0.10)) if len(gaps) else math.nan,
        "repeat_interval_q25_days": float(gaps.quantile(0.25)) if len(gaps) else math.nan,
        "repeat_interval_q75_days": float(gaps.quantile(0.75)) if len(gaps) else math.nan,
        "repeat_interval_q90_days": float(gaps.quantile(0.90)) if len(gaps) else math.nan,
        "repeat_interval_mean_days": float(gaps.mean()) if len(gaps) else math.nan,
        "activity_recency_spearman": _safe_corr(activity, recency),
        "activity_repeat_spearman": _safe_corr(activity, user_repeat),
    }


def prime_pantry_fidelity_metrics(events: pd.DataFrame, cutoff) -> dict[str, float]:
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    activity = frame.groupby("user_id").size().rename("activity")
    recency = (pd.to_datetime(cutoff, utc=True) - frame.groupby("user_id").timestamp.max()).dt.days
    rating_mean = frame.groupby("user_id").rating.mean()
    same_day = frame.groupby(["user_id", frame.timestamp.dt.date]).size()
    return {
        "rows": float(len(frame)), "users": float(frame.user_id.nunique()),
        "items": float(frame.item_id.nunique()),
        "activity_mean": float(activity.mean()), "activity_median": float(activity.median()),
        "activity_std": float(activity.std(ddof=0)),
        "recency_mean_days": float(recency.mean()), "recency_median_days": float(recency.median()),
        "rating_mean": float(frame.rating.mean()),
        "mean_user_rating_std": float(rating_mean.std(ddof=0)),
        "users_multiple_events_same_day": float(
            same_day[same_day > 1].reset_index().user_id.nunique()
        ),
        "activity_recency_spearman": _safe_corr(activity, recency),
        "activity_rating_spearman": _safe_corr(activity, rating_mean),
    }


def compare_fidelity(real: dict, generated: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for metric, real_value in real.items():
        for generator, values in generated.items():
            synthetic_value = values.get(metric, math.nan)
            absolute_error = abs(synthetic_value - real_value)
            relative_error = absolute_error / abs(real_value) if real_value not in (0, 0.0) else math.nan
            rows.append({
                "metric": metric, "generator": generator,
                "real": real_value, "synthetic": synthetic_value,
                "absolute_error": absolute_error, "relative_error": relative_error,
            })
    return pd.DataFrame(rows)


def item_popularity_js(real_events: pd.DataFrame, synthetic_events: pd.DataFrame) -> float:
    return _js_divergence(
        real_events.item_id.value_counts(), synthetic_events.item_id.value_counts()
    )

