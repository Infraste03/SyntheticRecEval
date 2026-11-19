from __future__ import annotations

import math
import pandas as pd


REFERENCE_CONTROLS_B2C = {
    "raw_returners_1_5": 5601,
    "raw_returners_2_5": 2794,
    "raw_returners_2_5_all_history_one_day": 1131,
    "raw_two_review_return_rate": 3.78,
    "deduplicated_two_review_return_rate": 5.03,
}

DEDUPLICATION_KEY = ["user_id", "item_id", "rating", "timestamp"]


def deduplicate_interactions(events: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Optional interaction-record deduplication used for sensitivity analysis."""
    duplicate_mask = events.duplicated(DEDUPLICATION_KEY, keep="first")
    deduplicated = events.loc[~duplicate_mask].copy()
    return deduplicated, {
        "key": DEDUPLICATION_KEY,
        "rows_before": int(len(events)),
        "rows_after": int(len(deduplicated)),
        "rows_removed": int(duplicate_mask.sum()),
    }


def _cohort_metrics(history: pd.DataFrame, followup: pd.DataFrame, prefix: str) -> tuple[dict, pd.DataFrame]:
    counts = history.groupby("user_id").size().rename("history_reviews")
    dates = history.groupby("user_id")["timestamp"].agg(
        first_history_event="min", last_history_event="max", distinct_history_days="nunique"
    )
    cohort = pd.concat([counts, dates], axis=1).reset_index()
    followup_users = set(followup.user_id.unique())
    cohort["eligible_history_user"] = True
    cohort["has_followup_event"] = cohort.user_id.isin(followup_users)
    cohort["next_item_evaluable"] = cohort.has_followup_event
    metrics: dict[str, int | float] = {}
    for n in range(1, 6):
        group = cohort[cohort.history_reviews == n]
        returned = int(group.has_followup_event.sum())
        metrics[f"{prefix}_reviews_{n}_users"] = int(len(group))
        metrics[f"{prefix}_reviews_{n}_returners"] = returned
        metrics[f"{prefix}_reviews_{n}_return_rate"] = (
            100 * returned / len(group) if len(group) else math.nan
        )
    low = cohort[cohort.history_reviews.between(1, 5)]
    two_to_five = cohort[cohort.history_reviews.between(2, 5)]
    metrics[f"{prefix}_eligible_1_5"] = int(len(low))
    metrics[f"{prefix}_returners_1_5"] = int(low.has_followup_event.sum())
    metrics[f"{prefix}_return_rate_1_5"] = 100 * float(low.has_followup_event.mean())
    metrics[f"{prefix}_returners_2_5"] = int(two_to_five.has_followup_event.sum())
    metrics[f"{prefix}_returners_2_5_all_history_one_day"] = int(
        ((two_to_five.has_followup_event) & (two_to_five.distinct_history_days == 1)).sum()
    )
    return metrics, cohort


def _behavior_metrics(history: pd.DataFrame, prefix: str) -> dict:
    ordered = history.sort_values(["user_id", "item_id", "timestamp", "event_id"]).copy()
    first_date = ordered.groupby(["user_id", "item_id"])["timestamp"].transform("min")
    ordered["is_repeated_item_on_later_date"] = ordered.timestamp > first_date
    distinct_dates = ordered[["user_id", "item_id", "timestamp"]].drop_duplicates()
    gaps = distinct_dates.sort_values(["user_id", "item_id", "timestamp"]).groupby(
        ["user_id", "item_id"]
    )["timestamp"].diff().dt.days.dropna()
    same_day = history.groupby(["user_id", history.timestamp.dt.date]).size()
    return {
        f"{prefix}_later_date_repeat_item_rate": 100 * float(
            ordered.is_repeated_item_on_later_date.mean()
        ),
        f"{prefix}_median_repeat_item_interval_days": (
            float(gaps.median()) if len(gaps) else math.nan
        ),
        f"{prefix}_users_with_multiple_history_events_same_day": int(
            same_day[same_day > 1].reset_index().user_id.nunique()
        ),
    }


def analyze_prime_pantry(
    raw_events: pd.DataFrame, raw_history: pd.DataFrame, raw_followup: pd.DataFrame
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    metrics: dict[str, int | float] = {
        "raw_rows": int(len(raw_events)),
        "raw_users": int(raw_events.user_id.nunique()),
        "raw_items": int(raw_events.item_id.nunique()),
        "raw_history_rows": int(len(raw_history)),
        "raw_followup_rows": int(len(raw_followup)),
    }
    raw_metrics, raw_cohort = _cohort_metrics(raw_history, raw_followup, "raw")
    metrics.update(raw_metrics)
    metrics["raw_two_review_return_rate"] = raw_metrics["raw_reviews_2_return_rate"]
    metrics.update(_behavior_metrics(raw_history, "raw"))

    deduplicated, dedup_report = deduplicate_interactions(raw_events)
    history_ids = set(raw_history.event_id)
    followup_ids = set(raw_followup.event_id)
    dedup_history = deduplicated[deduplicated.event_id.isin(history_ids)].copy()
    dedup_followup = deduplicated[deduplicated.event_id.isin(followup_ids)].copy()
    dedup_metrics, dedup_cohort = _cohort_metrics(dedup_history, dedup_followup, "deduplicated")
    metrics.update(dedup_metrics)
    metrics["deduplicated_two_review_return_rate"] = dedup_metrics[
        "deduplicated_reviews_2_return_rate"
    ]
    metrics.update(_behavior_metrics(dedup_history, "deduplicated"))
    metrics["deduplicated_rows"] = int(len(deduplicated))
    metrics["deduplicated_rows_removed"] = dedup_report["rows_removed"]

    rating_counts = raw_events.rating.value_counts(dropna=False).sort_index().rename_axis("rating")
    rating_table = rating_counts.rename("reviews").reset_index()
    rating_table["share_percent"] = 100 * rating_table.reviews / len(raw_events)
    return metrics, raw_cohort, dedup_cohort, rating_table, dedup_report


def reference_comparison_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for statistic, expected in REFERENCE_CONTROLS_B2C.items():
        actual = metrics.get(statistic, math.nan)
        difference = actual - expected if not pd.isna(actual) else math.nan
        tolerance = 0.01 if isinstance(expected, float) else 0
        rows.append({
            "statistic": statistic,
            "reference_result": expected,
            "recalculated_result": actual,
            "difference": difference,
            "status": "PASS" if not pd.isna(actual) and abs(difference) <= tolerance else "FAIL",
        })
    return pd.DataFrame(rows)

