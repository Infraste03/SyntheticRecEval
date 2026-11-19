from __future__ import annotations
import math
import pandas as pd


REFERENCE_CONTROLS = {
    "total_1_5": 83, "return_1_5": 16, "no_return_1_5": 67,
    "return_rate_1_5": 19.28, "total_gt_5": 150, "return_gt_5": 116,
    "no_return_gt_5": 34, "return_rate_gt_5": 77.33,
    "post_cutoff_new_users": 5, "aggregate_repeat_rate": 63.36,
    "mean_user_repeat_rate": 24.86, "median_repeat_interval_days": 138.0,
    "recent_low_history_total": 23, "recent_low_history_return": 8,
    "stale_low_history_total": 60, "stale_low_history_return": 8,
    **{f"orders_{n}_users": v for n, v in {1: 42, 2: 14, 3: 13, 4: 8, 5: 6}.items()},
    **{f"orders_{n}_return": v for n, v in {1: 5, 2: 4, 3: 3, 4: 3, 5: 1}.items()},
}


def _order_table(events: pd.DataFrame) -> pd.DataFrame:
    checks = events.groupby("order_id").agg(
        users=("user_id", "nunique"), dates=("timestamp", "nunique")
    )
    bad = checks[(checks.users != 1) | (checks.dates != 1)]
    if not bad.empty:
        raise ValueError(f"ORDER_ID must map to one user and timestamp; invalid: {bad.index[:5].tolist()}")
    return events.groupby("order_id", as_index=False).agg(
        user_id=("user_id", "first"), timestamp=("timestamp", "first"),
        basket_size_rows=("item_id", "size"), basket_size_items=("item_id", "nunique"),
    )


def analyze_b2b(history: pd.DataFrame, followup: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Calculate the preregistered B2B reference metrics."""
    h_orders, f_orders = _order_table(history), _order_table(followup)
    counts = h_orders.groupby("user_id")["order_id"].nunique().rename("history_orders")
    last = h_orders.groupby("user_id")["timestamp"].max().rename("last_history_order")
    returned = set(f_orders["user_id"].unique())
    cohort = pd.concat([counts, last], axis=1).reset_index()
    cohort["returned"] = cohort["user_id"].isin(returned)
    # Keep cohort membership, observed return, and evaluation eligibility explicit.
    # For next-item evaluation a target must actually exist in the follow-up window.
    cohort["eligible_history_user"] = True
    cohort["has_followup_event"] = cohort["returned"]
    cohort["next_item_evaluable"] = cohort["has_followup_event"]
    cutoff = pd.Timestamp("2028-12-20", tz="UTC")
    cohort["recency_days"] = (cutoff - pd.to_datetime(cohort.last_history_order, utc=True)).dt.days

    metrics: dict[str, float | int] = {}
    for n in range(1, 6):
        g = cohort[cohort.history_orders == n]
        metrics[f"orders_{n}_users"] = int(len(g))
        metrics[f"orders_{n}_return"] = int(g.returned.sum())
    low, high = cohort[cohort.history_orders <= 5], cohort[cohort.history_orders > 5]
    for label, group in (("1_5", low), ("gt_5", high)):
        total, ret = len(group), int(group.returned.sum())
        metrics[f"total_{label}"] = total
        metrics[f"return_{label}"] = ret
        metrics[f"no_return_{label}"] = total - ret
        metrics[f"return_rate_{label}"] = 100 * ret / total if total else math.nan
    history_users = set(history.user_id.unique())
    metrics["post_cutoff_new_users"] = len(set(followup.user_id.unique()) - history_users)
    recent, stale = low[low.recency_days <= 365], low[low.recency_days > 365]
    metrics.update({
        "recent_low_history_total": len(recent),
        "recent_low_history_return": int(recent.returned.sum()),
        "stale_low_history_total": len(stale),
        "stale_low_history_return": int(stale.returned.sum()),
    })

    oi = history[["order_id", "user_id", "item_id", "timestamp"]].drop_duplicates(
        ["order_id", "item_id"]
    ).sort_values(["user_id", "item_id", "timestamp", "order_id"])
    first_date = oi.groupby(["user_id", "item_id"])["timestamp"].transform("min")
    oi["is_repeat"] = oi["timestamp"] > first_date
    metrics["aggregate_repeat_rate"] = 100 * float(oi.is_repeat.mean()) if len(oi) else math.nan
    user_rates = oi.groupby("user_id")["is_repeat"].mean()
    metrics["mean_user_repeat_rate"] = 100 * float(user_rates.mean()) if len(user_rates) else math.nan
    distinct_dates = oi[["user_id", "item_id", "timestamp"]].drop_duplicates()
    distinct_dates = distinct_dates.sort_values(["user_id", "item_id", "timestamp"])
    gaps = distinct_dates.groupby(["user_id", "item_id"])["timestamp"].diff().dt.days.dropna()
    metrics["median_repeat_interval_days"] = float(gaps.median()) if len(gaps) else math.nan
    metrics.update({
        "raw_history_rows": len(history), "history_orders": h_orders.order_id.nunique(),
        "history_users": history.user_id.nunique(), "history_items": history.item_id.nunique(),
        "distinct_order_item_pairs": len(oi),
    })
    return metrics, cohort, oi


def reference_comparison_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for statistic, expected in REFERENCE_CONTROLS.items():
        actual = metrics.get(statistic, math.nan)
        difference = actual - expected if not pd.isna(actual) else math.nan
        tolerance = 0.01 if isinstance(expected, float) else 0
        status = "PASS" if not pd.isna(actual) and abs(difference) <= tolerance else "FAIL"
        rows.append({"statistic": statistic, "reference_result": expected,
                     "recalculated_result": actual, "difference": difference, "status": status})
    return pd.DataFrame(rows)

