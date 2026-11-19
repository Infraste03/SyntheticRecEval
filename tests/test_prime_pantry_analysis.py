import pandas as pd
import pytest

from synthetic_rec_eval.analysis.prime_pantry import (
    analyze_prime_pantry, deduplicate_interactions,
)
from synthetic_rec_eval.data.split import temporal_split


def reviews(rows):
    frame = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["event_id"] = [f"r{i}" for i in range(len(frame))]
    return frame


def test_raw_dedup_same_day_and_no_leakage():
    frame = reviews([
        ("u1", "a", 5.0, "2017-10-02"),
        ("u1", "a", 5.0, "2017-10-02"),  # exact interaction duplicate
        ("u1", "b", 2.0, "2017-10-02"),  # same day remains unordered
        ("u2", "c", 4.0, "2017-01-01"),
        ("u1", "a", 5.0, "2017-10-03"),  # follow-up
        ("u3", "d", 5.0, "2018-10-02"),  # first seen during follow-up
        ("u1", "e", 5.0, "2018-10-03"),  # outside
    ])
    split = temporal_split(frame, {
        "history_end": "2017-10-02T23:59:59Z",
        "followup_start": "2017-10-03T00:00:00Z",
        "followup_end": "2018-10-02T23:59:59Z",
    })
    metrics, cohort, _, _, report = analyze_prime_pantry(
        frame, split.history, split.followup
    )
    assert metrics["raw_reviews_3_users"] == 1
    assert metrics["raw_returners_1_5"] == 1
    assert len(cohort) == 2 and "u3" not in set(cohort.user_id)
    assert cohort.next_item_evaluable.sum() == 1
    assert report["rows_removed"] == 1
    deduped, _ = deduplicate_interactions(frame)
    assert len(deduped) == 6
    # The later repeated item is follow-up and must not leak into history features.
    assert metrics["raw_later_date_repeat_item_rate"] == 0.0


def test_rating_is_part_of_documented_deduplication_key():
    frame = reviews([
        ("u1", "a", 4.0, "2017-01-01"),
        ("u1", "a", 5.0, "2017-01-01"),
    ])
    deduped, report = deduplicate_interactions(frame)
    assert len(deduped) == 2
    assert report["key"] == ["user_id", "item_id", "rating", "timestamp"]

