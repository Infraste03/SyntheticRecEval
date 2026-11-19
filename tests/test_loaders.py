import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from synthetic_rec_eval.data.loaders import load_b2b, load_prime_pantry


def test_b2b_loader_requires_exact_file_count_and_preserves_duplicates(tmp_path: Path):
    data = tmp_path / "b2b"
    data.mkdir()
    row = "ORDER_ID;CUSTOMER_ID;ITEM_ID;REQUEST_DATE\no1;u1;i1;2028-01-01\no1;u1;i1;2028-01-01\n"
    for n in range(6):
        (data / f"part{n}.csv").write_text(row, encoding="utf-8")
    config = {"dataset": {"input_dir": str(data), "expected_files": 6, "separator": ";",
        "columns": {"order_id": "ORDER_ID", "user_id": "CUSTOMER_ID",
                    "item_id": "ITEM_ID", "timestamp": "REQUEST_DATE"}}}
    frame, report = load_b2b(config)
    assert len(frame) == 12
    # Duplicate accounting is global across all six concatenated source files.
    assert report["duplicate_rows_beyond_first"] == 11
    assert frame.event_id.nunique() == 12
    (data / "seventh.csv").write_text(row, encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Expected 6"):
        load_b2b(config)


def test_prime_pantry_same_day_events_remain_separate_and_dedup_is_optional(tmp_path: Path):
    path = tmp_path / "reviews.json.gz"
    rows = [
        {"reviewerID": "u1", "asin": "a", "unixReviewTime": 1506902400, "overall": 5},
        {"reviewerID": "u1", "asin": "b", "unixReviewTime": 1506902400, "overall": 2},
        {"reviewerID": "u1", "asin": "b", "unixReviewTime": 1506902400, "overall": 2},
    ]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    base = {"dataset": {"input_path": str(path), "timestamp_unit": "s",
        "columns": {"user_id": "reviewerID", "item_id": "asin",
                    "timestamp": "unixReviewTime", "rating": "overall"},
        "deduplicate": False, "positive_rating_threshold": None}}
    frame, report = load_prime_pantry(base)
    assert len(frame) == 3
    assert frame.order_id.isna().all() and frame.basket_id.isna().all()
    assert report["duplicate_rows_beyond_first"] == 1
    base["dataset"]["deduplicate"] = True
    deduped, _ = load_prime_pantry(base)
    assert len(deduped) == 2

