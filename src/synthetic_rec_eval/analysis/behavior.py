from __future__ import annotations
import pandas as pd


def behavioral_statistics(events: pd.DataFrame, cutoff: str | pd.Timestamp) -> dict:
    """Generic descriptive statistics computed only from events at/before cutoff."""
    end = pd.Timestamp(cutoff, tz="UTC")
    hist = events[pd.to_datetime(events["timestamp"], utc=True) <= end].copy()
    per_user = hist.groupby("user_id").agg(
        interactions=("event_id", "nunique"),
        distinct_items=("item_id", "nunique"),
        first_event=("timestamp", "min"), last_event=("timestamp", "max"),
    )
    per_user["history_days"] = (
        pd.to_datetime(per_user["last_event"], utc=True)
        - pd.to_datetime(per_user["first_event"], utc=True)
    ).dt.days
    per_user["recency_days"] = (
        end - pd.to_datetime(per_user["last_event"], utc=True)
    ).dt.days
    popularity = hist.groupby("item_id")["event_id"].nunique().sort_values(ascending=False)
    return {
        "users": int(hist["user_id"].nunique()),
        "items": int(hist["item_id"].nunique()),
        "events": int(hist["event_id"].nunique()),
        "interactions_per_user": per_user["interactions"].describe().to_dict(),
        "history_days": per_user["history_days"].describe().to_dict(),
        "recency_days": per_user["recency_days"].describe().to_dict(),
        "item_popularity": popularity.describe().to_dict(),
    }

