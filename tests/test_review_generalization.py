import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.review_generalization import (
    exact_item_set_history_copy_rate, exact_review_pattern_copy_rate,
    jensen_shannon_distance, ks_distance, prime_behavior_metrics,
    review_activity_stratum, wasserstein_1d,
)


def events(rows):
    frame = pd.DataFrame(
        rows, columns=["user_id", "item_id", "timestamp", "rating"]
    )
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["event_id"] = [f"e{i}" for i in range(len(frame))]
    return frame


def test_repeat_requires_a_later_date_not_a_duplicate_timestamp():
    frame = events([
        ("u1", "a", "2016-01-01", 5),
        ("u1", "a", "2016-01-01", 5),
        ("u1", "a", "2016-01-03", 4),
    ])
    result = prime_behavior_metrics(frame, "2016-12-31T23:59:59Z")
    assert result["later_date_repeat_rate"] == pytest.approx(1 / 3)
    assert result["median_repeat_interval_days"] == 2


def test_ks_is_zero_for_identical_samples():
    values = pd.Series([1, 1, 2, 4])
    assert ks_distance(values, values) == 0


def test_exact_review_pattern_copy_rate_ignores_user_identity():
    real = events([("r1", "a", "2016-01-01", 5), ("r2", "b", "2016-01-02", 4)])
    synthetic = events([("s1", "a", "2016-01-01", 5), ("s2", "c", "2016-01-02", 4)])
    assert exact_review_pattern_copy_rate(real, synthetic) == pytest.approx(0.5)


def test_exact_item_set_history_copy_rate():
    real = events([("r1", "a", "2016-01-01", 5), ("r1", "b", "2016-01-02", 4)])
    synthetic = events([
        ("s1", "b", "2016-01-03", 5), ("s1", "a", "2016-01-04", 4),
        ("s2", "c", "2016-01-05", 3),
    ])
    assert exact_item_set_history_copy_rate(real, synthetic) == pytest.approx(0.5)


def test_distribution_distances_and_activity_strata():
    left = pd.Series([1, 2, 3, 4])
    assert wasserstein_1d(left, left) == 0
    counts = pd.Series({"a": 2, "b": 1})
    assert jensen_shannon_distance(counts, counts) == 0
    strata = review_activity_stratum(pd.Series([1, 2, 5, 6, 20, 21]))
    assert strata.tolist() == [
        "events_1", "events_2_5", "events_2_5",
        "events_6_20", "events_6_20", "events_21_plus",
    ]
