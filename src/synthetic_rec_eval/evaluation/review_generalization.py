from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd


def prime_user_profiles(events: pd.DataFrame, cutoff) -> pd.DataFrame:
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    end = pd.to_datetime(cutoff, utc=True)
    if (frame.timestamp > end).any():
        raise ValueError("Prime Pantry events exceed the training cutoff")
    first_item = frame.groupby(["user_id", "item_id"]).timestamp.transform("min")
    frame["later_date_repeat"] = frame.timestamp > first_item
    profile = frame.groupby("user_id").agg(
        events=("event_id", "nunique"), unique_items=("item_id", "nunique"),
        first_date=("timestamp", "min"), last_date=("timestamp", "max"),
        rating_mean=("rating", "mean"), rating_std=("rating", "std"),
        repeat_rate=("later_date_repeat", "mean"),
    )
    profile["history_span_days"] = (profile.last_date - profile.first_date).dt.days
    profile["recency_days"] = (end - profile.last_date).dt.days
    return profile.reset_index()


def _gini(values: np.ndarray) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    if len(values) == 0 or values.sum() <= 0:
        return math.nan
    positions = np.arange(1, len(values) + 1, dtype=float)
    return float(
        2 * np.sum(positions * values) / (len(values) * values.sum())
        - (len(values) + 1) / len(values)
    )


def prime_behavior_metrics(
    events: pd.DataFrame, cutoff, catalog: set[str] | None = None,
) -> dict[str, float]:
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    profile = prime_user_profiles(frame, cutoff)
    fixed_catalog = sorted(catalog or set(frame.item_id.astype(str)))
    popularity = frame.item_id.astype(str).value_counts().reindex(
        fixed_catalog, fill_value=0
    )
    first_item = frame.groupby(["user_id", "item_id"]).timestamp.transform("min")
    repeats = frame.timestamp > first_item
    repeat_dates = frame[["user_id", "item_id", "timestamp"]].drop_duplicates().sort_values(
        ["user_id", "item_id", "timestamp"]
    )
    gaps = repeat_dates.groupby(["user_id", "item_id"]).timestamp.diff().dt.days.dropna()
    same_day = frame.groupby(["user_id", frame.timestamp.dt.floor("D")]).size()
    total = float(popularity.sum())
    top_n = max(1, int(math.ceil(len(popularity) * 0.10)))
    return {
        "rows": float(len(frame)), "users": float(frame.user_id.nunique()),
        "items": float(frame.item_id.nunique()),
        "activity_mean": float(profile.events.mean()),
        "activity_median": float(profile.events.median()),
        "activity_std": float(profile.events.std(ddof=0)),
        "recency_mean_days": float(profile.recency_days.mean()),
        "recency_median_days": float(profile.recency_days.median()),
        "history_span_mean_days": float(profile.history_span_days.mean()),
        "rating_mean": float(frame.rating.mean()),
        "within_user_rating_std_mean": float(profile.rating_std.fillna(0).mean()),
        "users_multiple_events_same_day": float(
            same_day[same_day > 1].reset_index().user_id.nunique()
        ),
        "later_date_repeat_rate": float(repeats.mean()),
        "mean_user_repeat_rate": float(profile.repeat_rate.mean()),
        "median_repeat_interval_days": float(gaps.median()) if len(gaps) else math.nan,
        "item_popularity_gini": _gini(popularity.to_numpy()),
        "top_10pct_interaction_share": float(
            popularity.nlargest(top_n).sum() / total
        ) if total else math.nan,
    }


def ks_distance(left: pd.Series, right: pd.Series) -> float:
    left = pd.to_numeric(left, errors="coerce").dropna().to_numpy(dtype=float)
    right = pd.to_numeric(right, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(left) or not len(right):
        return math.nan
    values = np.sort(np.unique(np.r_[left, right]))
    left_sorted, right_sorted = np.sort(left), np.sort(right)
    left_cdf = np.searchsorted(left_sorted, values, side="right") / len(left_sorted)
    right_cdf = np.searchsorted(right_sorted, values, side="right") / len(right_sorted)
    return float(np.max(np.abs(left_cdf - right_cdf)))


def profile_distribution_distances(real: pd.DataFrame, synthetic: pd.DataFrame) -> dict[str, float]:
    columns = [
        "events", "unique_items", "recency_days", "history_span_days",
        "rating_mean", "repeat_rate",
    ]
    return {f"{column}_ks": ks_distance(real[column], synthetic[column]) for column in columns}


def exact_review_pattern_copy_rate(real: pd.DataFrame, synthetic: pd.DataFrame) -> float:
    columns = ["item_id", "rating", "timestamp"]
    real_patterns = set(map(tuple, real[columns].astype(str).to_numpy()))
    copied = [tuple(row) in real_patterns for row in synthetic[columns].astype(str).to_numpy()]
    return float(np.mean(copied)) if copied else math.nan


def _item_set_signatures(events: pd.DataFrame) -> pd.Series:
    return events.groupby("user_id").item_id.apply(
        lambda values: hashlib.sha256(
            "\x1f".join(sorted(set(map(str, values)))).encode()
        ).hexdigest()
    )


def exact_item_set_history_copy_rate(real: pd.DataFrame, synthetic: pd.DataFrame) -> float:
    real_signatures = set(_item_set_signatures(real))
    synthetic_signatures = _item_set_signatures(synthetic)
    return float(synthetic_signatures.isin(real_signatures).mean())


def review_activity_stratum(events: pd.Series) -> pd.Series:
    values = pd.to_numeric(events, errors="raise")
    return pd.Series(
        np.select(
            [values.eq(1), values.between(2, 5), values.between(6, 20)],
            ["events_1", "events_2_5", "events_6_20"],
            default="events_21_plus",
        ),
        index=events.index,
        dtype="string",
    )


def jensen_shannon_distance(left: pd.Series, right: pd.Series) -> float:
    index = left.index.union(right.index)
    p = left.reindex(index, fill_value=0).astype(float).to_numpy()
    q = right.reindex(index, fill_value=0).astype(float).to_numpy()
    if p.sum() <= 0 or q.sum() <= 0:
        return math.nan
    p, q = p / p.sum(), q / q.sum()
    middle = 0.5 * (p + q)

    def kl(values: np.ndarray, reference: np.ndarray) -> float:
        mask = values > 0
        return float(np.sum(values[mask] * np.log2(values[mask] / reference[mask])))

    return float(math.sqrt(0.5 * kl(p, middle) + 0.5 * kl(q, middle)))


def wasserstein_1d(left: pd.Series, right: pd.Series) -> float:
    left = np.sort(pd.to_numeric(left, errors="coerce").dropna().to_numpy(float))
    right = np.sort(pd.to_numeric(right, errors="coerce").dropna().to_numpy(float))
    if not len(left) or not len(right):
        return math.nan
    quantiles = (np.arange(max(len(left), len(right))) + 0.5) / max(len(left), len(right))
    left_q = np.quantile(left, quantiles, method="linear")
    right_q = np.quantile(right, quantiles, method="linear")
    return float(np.mean(np.abs(left_q - right_q)))
