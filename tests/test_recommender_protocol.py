import json

import pandas as pd
import pytest

from synthetic_rec_eval.evaluation.recommender_protocol import (
    analytical_order_items, build_validation_protocol,
)


PROTOCOL = {
    "train_end": "2027-12-20T23:59:59Z",
    "validation_start": "2027-12-21T00:00:00Z",
    "validation_end": "2028-12-20T23:59:59Z",
    "test_start": "2028-12-21T00:00:00Z",
    "test_end": "2029-12-20T23:59:59Z",
    "same_timestamp_order_policy": "union_target_items_preserve_order_ids",
}


def events(rows):
    frame = pd.DataFrame(rows, columns=["order_id", "user_id", "item_id", "timestamp"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    frame["event_id"] = [f"e{i}" for i in range(len(frame))]
    frame["basket_id"] = frame.order_id
    return frame


def test_r0_builds_catalog_cohorts_and_leakage_safe_queries():
    frame = events([
        ("o1", "u1", "a", "2027-01-01"),
        ("o1", "u1", "b", "2027-01-01"),
        ("o1", "u1", "b", "2027-01-01"),  # raw duplicate
        ("o2", "u1", "a", "2027-12-20"),
        ("o3", "u2", "c", "2027-06-01"),  # no validation return
        ("o4", "u1", "a", "2028-01-10"),  # repeat, in catalog
        ("o4", "u1", "x", "2028-01-10"),  # novel, out of catalog
        ("o5", "u3", "d", "2028-02-01"),  # new validation user
    ])
    result = build_validation_protocol(frame, PROTOCOL)
    assert set(result.catalog.item_id) == {"a", "b", "c"}
    assert len(result.queries) == 1
    query = result.queries.iloc[0]
    assert query.user_id == "u1"
    assert json.loads(query.target_items) == ["a", "x"]
    assert json.loads(query.in_catalog_target_items) == ["a"]
    assert json.loads(query.out_of_catalog_target_items) == ["x"]
    assert query.repeat_target_count == 1
    assert query.novel_target_count == 1
    assert query.history_order_count == 2
    assert query.training_order_count == 2
    assert query.cohort == "orders_1_5"
    assert result.summary["validation_new_users_excluded"] == 1
    assert result.summary["validation_target_catalog_coverage"] == pytest.approx(.5)
    assert (result.checks.status == "PASS").all()


def test_same_timestamp_orders_are_unioned_without_inventing_order():
    frame = events([
        ("o1", "u1", "a", "2027-01-01"),
        ("o2", "u1", "b", "2028-01-10"),
        ("o3", "u1", "c", "2028-01-10"),
        ("o4", "u1", "d", "2028-02-10"),
    ])
    query = build_validation_protocol(frame, PROTOCOL).queries.iloc[0]
    assert query.target_order_count == 2
    assert json.loads(query.target_order_ids) == ["o2", "o3"]
    assert json.loads(query.target_items) == ["b", "c"]
    assert query.history_order_count == 1


def test_r0_rejects_any_test_event_at_api_boundary():
    frame = events([
        ("o1", "u1", "a", "2027-01-01"),
        ("o2", "u1", "a", "2029-01-01"),
    ])
    with pytest.raises(ValueError, match="sealed-test violation"):
        build_validation_protocol(frame, PROTOCOL)


def test_order_integrity_rejects_cross_user_and_cross_timestamp_ids():
    cross_user = events([
        ("o1", "u1", "a", "2027-01-01"),
        ("o1", "u2", "b", "2027-01-01"),
    ])
    with pytest.raises(ValueError, match="ORDER_ID"):
        analytical_order_items(cross_user)
    cross_time = events([
        ("o1", "u1", "a", "2027-01-01"),
        ("o1", "u1", "b", "2027-01-02"),
    ])
    with pytest.raises(ValueError, match="ORDER_ID"):
        analytical_order_items(cross_time)


def test_cutoff_is_inclusive_and_cohorts_use_distinct_orders():
    rows = [("o0", "u1", "a", "2027-12-20")]
    rows += [(f"o{i}", "u2", "a", f"2027-01-{i:02d}") for i in range(1, 7)]
    rows += [(f"p{i}", "u3", "a", f"2027-02-{i:02d}") for i in range(1, 22)]
    rows += [
        ("v1", "u1", "a", "2028-01-01"),
        ("v2", "u2", "a", "2028-01-01"),
        ("v3", "u3", "a", "2028-01-01"),
    ]
    result = build_validation_protocol(events(rows), PROTOCOL)
    labels = result.cohorts.set_index("user_id").cohort.to_dict()
    assert labels == {
        "u1": "orders_1_5", "u2": "orders_6_20", "u3": "orders_21_plus"
    }
    assert result.training_events.timestamp.max() == pd.Timestamp("2027-12-20", tz="UTC")
