import pandas as pd

from synthetic_rec_eval.evaluation.release import (
    b2b_release_checks, checks_pass, frame_content_sha256,
    normalize_release_frame,
)


def release_fixture():
    frame = pd.DataFrame({
        "user_id": ["syn_user_a", "syn_user_a", "syn_user_b"],
        "item_id": ["i1", "i2", "i1"],
        "timestamp": pd.to_datetime(
            ["2027-01-01", "2027-01-01", "2027-02-01"], utc=True
        ),
        "event_id": ["syn_event_1", "syn_event_2", "syn_event_3"],
        "basket_id": ["syn_order_1", "syn_order_1", "syn_order_2"],
        "order_id": ["syn_order_1", "syn_order_1", "syn_order_2"],
        "rating": pd.array([pd.NA, pd.NA, pd.NA], dtype="Float64"),
        "domain": ["b2b_synthetic", "b2b_synthetic", "b2b_synthetic"],
        "source_file": [pd.NA, pd.NA, pd.NA],
        "source_row": [pd.NA, pd.NA, pd.NA],
    })
    return normalize_release_frame(frame)


def test_release_checks_accept_valid_synthetic_b2b_events():
    frame = release_fixture()
    checks = b2b_release_checks(
        frame, "2027-12-20", {"rows": 3, "users": 2, "items": 2, "orders": 2},
        synthetic=True,
        real_identifiers={"user_id": {"real"}, "order_id": set(), "event_id": set()},
    )
    assert checks_pass(checks)


def test_release_checks_reject_duplicate_order_item_and_future_event():
    frame = pd.concat([release_fixture(), release_fixture().iloc[[0]]], ignore_index=True)
    frame.loc[0, "timestamp"] = pd.Timestamp("2028-01-01", tz="UTC")
    checks = b2b_release_checks(frame, "2027-12-20")
    failures = {row["check"] for row in checks if row["status"] == "FAIL"}
    assert "timestamps_within_training" in failures
    assert "event_ids_unique" in failures
    assert "order_item_pairs_unique" in failures


def test_release_content_hash_ignores_input_row_order():
    frame = release_fixture()
    reversed_frame = frame.iloc[::-1].reset_index(drop=True)
    assert frame_content_sha256(frame) == frame_content_sha256(reversed_frame)

