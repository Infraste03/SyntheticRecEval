from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


RELEASE_COLUMNS = [
    "user_id", "item_id", "timestamp", "event_id", "basket_id",
    "order_id", "rating", "domain", "source_file", "source_row",
]
REQUIRED_B2B_FIELDS = [
    "user_id", "item_id", "timestamp", "event_id", "basket_id", "order_id",
]


def normalize_release_frame(events: pd.DataFrame) -> pd.DataFrame:
    """Return a stable normalized schema without changing event semantics."""
    frame = events.copy()
    for column in RELEASE_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    frame = frame[RELEASE_COLUMNS]
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    for column in ("user_id", "item_id", "event_id", "basket_id", "order_id", "domain"):
        frame[column] = frame[column].astype("string")
    frame["rating"] = pd.to_numeric(frame.rating, errors="coerce").astype("Float64")
    return frame.sort_values(
        ["timestamp", "order_id", "item_id", "event_id"], kind="mergesort"
    ).reset_index(drop=True)


def frame_content_sha256(events: pd.DataFrame) -> str:
    """Hash normalized event content independently from Parquet metadata."""
    frame = normalize_release_frame(events)
    digest = hashlib.sha256()
    digest.update("\x1f".join(RELEASE_COLUMNS).encode("utf-8"))
    digest.update(b"\n")
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                values.append("<NA>")
            elif isinstance(value, pd.Timestamp):
                values.append(value.isoformat())
            else:
                values.append(str(value))
        digest.update("\x1f".join(values).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def release_counts(events: pd.DataFrame) -> dict[str, int]:
    return {
        "rows": int(len(events)),
        "users": int(events.user_id.nunique()),
        "items": int(events.item_id.nunique()),
        "orders": int(events.order_id.nunique()),
    }


def b2b_release_checks(
    events: pd.DataFrame,
    train_end,
    expected_counts: dict[str, int] | None = None,
    synthetic: bool = False,
    real_identifiers: dict[str, set[str]] | None = None,
) -> list[dict]:
    """Machine-readable release invariants; every row must pass."""
    frame = normalize_release_frame(events)
    end = pd.to_datetime(train_end, utc=True)
    rows: list[dict] = []

    def add(check: str, passed: bool, detail: str) -> None:
        rows.append({
            "check": check,
            "status": "PASS" if passed else "FAIL",
            "detail": detail,
        })

    missing_columns = sorted(set(RELEASE_COLUMNS) - set(events.columns))
    add("normalized_schema", not missing_columns, f"missing={missing_columns}")
    nulls = frame[REQUIRED_B2B_FIELDS].isna().sum()
    add("required_fields_non_null", int(nulls.sum()) == 0, json.dumps(nulls.to_dict()))
    add("timestamps_within_training", bool((frame.timestamp <= end).all()),
        f"maximum={frame.timestamp.max()}, train_end={end}")
    add("event_ids_unique", not frame.event_id.duplicated().any(),
        f"duplicates={int(frame.event_id.duplicated().sum())}")
    duplicate_pairs = int(frame.duplicated(["order_id", "item_id"]).sum())
    add("order_item_pairs_unique", duplicate_pairs == 0,
        f"duplicates_beyond_first={duplicate_pairs}")
    add("basket_matches_order", bool(frame.basket_id.eq(frame.order_id).all()),
        "basket_id must equal order_id for B2B events")
    order_map = frame.groupby("order_id").agg(
        users=("user_id", "nunique"), timestamps=("timestamp", "nunique")
    )
    invalid_orders = int(((order_map.users != 1) | (order_map.timestamps != 1)).sum())
    add("one_user_and_timestamp_per_order", invalid_orders == 0,
        f"invalid_orders={invalid_orders}")
    expected_domain = "b2b_synthetic" if synthetic else "b2b"
    add("domain_matches_release_type",
        bool(frame.domain.fillna("").eq(expected_domain).all()),
        f"observed={sorted(frame.domain.dropna().unique().tolist())}, "
        f"expected={expected_domain}")

    counts = release_counts(frame)
    if expected_counts is not None:
        for key, expected in expected_counts.items():
            add(f"expected_{key}", counts[key] == int(expected),
                f"observed={counts[key]}, expected={int(expected)}")

    if synthetic:
        add("synthetic_user_prefix",
            bool(frame.user_id.str.startswith("syn_user_").all()),
            "all synthetic users must use the syn_user_ prefix")
        identifiers = real_identifiers or {}
        for column in ("user_id", "order_id", "event_id"):
            overlap = set(frame[column].dropna().astype(str)) & identifiers.get(column, set())
            add(f"no_real_{column}_reuse", not overlap, f"overlap_count={len(overlap)}")
    return rows


def checks_pass(checks: list[dict]) -> bool:
    return all(row["status"] == "PASS" for row in checks)


def write_checks(path: str | Path, checks: list[dict]) -> None:
    pd.DataFrame(checks).to_csv(path, index=False)

