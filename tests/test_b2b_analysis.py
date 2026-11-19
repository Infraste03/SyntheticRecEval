import pandas as pd
import pytest

from synthetic_rec_eval.analysis.b2b import analyze_b2b
from synthetic_rec_eval.data.split import temporal_split


def events(rows):
    frame = pd.DataFrame(rows, columns=["order_id", "user_id", "item_id", "timestamp"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["event_id"] = [f"e{i}" for i in range(len(frame))]
    frame["basket_id"] = frame.order_id
    return frame


def test_orders_baskets_duplicates_cutoff_and_returns():
    frame = events([
        ("o1", "u1", "a", "2028-01-01"),
        ("o1", "u1", "b", "2028-01-01"),  # multi-item, one order
        ("o1", "u1", "b", "2028-01-01"),  # raw duplicate retained
        ("o2", "u1", "a", "2028-12-20"),  # cutoff is history
        ("o3", "u2", "c", "2027-01-01"),  # eligible, no return
        ("o4", "u1", "a", "2028-12-21"),  # first follow-up day
        ("o5", "u3", "d", "2029-12-20"),  # new post-cutoff user
        ("o6", "u1", "x", "2029-12-21"),  # outside follow-up
    ])
    split = temporal_split(frame, {
        "history_end": "2028-12-20", "followup_start": "2028-12-21",
        "followup_end": "2029-12-20",
    })
    assert set(split.history.order_id) == {"o1", "o2", "o3"}
    assert set(split.followup.order_id) == {"o4", "o5"}
    assert set(split.outside.order_id) == {"o6"}
    metrics, cohort, oi = analyze_b2b(split.history, split.followup)
    assert metrics["history_orders"] == 3
    assert metrics["distinct_order_item_pairs"] == 4
    assert metrics["post_cutoff_new_users"] == 1
    assert metrics["return_1_5"] == 1
    assert len(cohort) == 2  # users first observed later are excluded
    assert cohort.eligible_history_user.all()
    assert cohort.next_item_evaluable.sum() == 1
    assert metrics["aggregate_repeat_rate"] == pytest.approx(25.0)
    # u1 has 1 repeat in 3 order-item pairs, u2 has 0 in 1; users weigh equally.
    assert metrics["mean_user_repeat_rate"] == pytest.approx(100 / 6)
    assert metrics["median_repeat_interval_days"] == 354


def test_same_day_is_not_a_repeat_or_positive_interval():
    history = events([
        ("o1", "u1", "a", "2028-01-01"),
        ("o2", "u1", "a", "2028-01-01"),
    ])
    metrics, _, oi = analyze_b2b(history, history.iloc[0:0])
    assert not oi.is_repeat.any()
    assert pd.isna(metrics["median_repeat_interval_days"])


def test_order_id_must_not_cross_users_or_dates():
    bad = events([
        ("o1", "u1", "a", "2028-01-01"),
        ("o1", "u2", "b", "2028-01-01"),
    ])
    with pytest.raises(ValueError, match="ORDER_ID"):
        analyze_b2b(bad, bad.iloc[0:0])

