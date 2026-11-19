from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib

import pandas as pd

NORMALIZED_COLUMNS = [
    "user_id", "item_id", "timestamp", "event_id", "basket_id",
    "order_id", "rating", "domain", "source_file", "source_row",
]


def _require_columns(frame: pd.DataFrame, columns: list[str], source: Path) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def _event_ids(frame: pd.DataFrame, prefix: str) -> pd.Series:
    def digest(row: pd.Series) -> str:
        value = "\x1f".join(str(row[c]) for c in ("source_file", "source_row"))
        return f"{prefix}:{hashlib.sha256(value.encode()).hexdigest()[:20]}"
    return frame.apply(digest, axis=1)


def load_b2b(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load all original B2B CSV rows without silently deduplicating them."""
    ds = config["dataset"]
    root = Path(ds["input_dir"])
    files = sorted(root.glob(ds.get("file_glob", "*.csv")))
    expected = int(ds.get("expected_files", 6))
    if len(files) != expected:
        raise FileNotFoundError(
            f"Expected {expected} B2B CSV files in {root}, found {len(files)}: "
            f"{[p.name for p in files]}"
        )
    col = ds["columns"]
    required = [col[k] for k in ("order_id", "user_id", "item_id", "timestamp")]
    parts: list[pd.DataFrame] = []
    for path in files:
        raw = pd.read_csv(path, sep=ds.get("separator", ";"), dtype="string")
        _require_columns(raw, required, path)
        out = pd.DataFrame({
            "user_id": raw[col["user_id"]],
            "item_id": raw[col["item_id"]],
            "timestamp": pd.to_datetime(raw[col["timestamp"]], errors="raise", utc=True),
            "basket_id": raw[col["order_id"]],
            "order_id": raw[col["order_id"]],
            "rating": pd.Series(pd.NA, index=raw.index, dtype="Float64"),
            "domain": ds.get("domain", "b2b"),
            "source_file": path.name,
            "source_row": range(1, len(raw) + 1),
        })
        out["event_id"] = _event_ids(out, "b2b")
        parts.append(out[NORMALIZED_COLUMNS])
    frame = pd.concat(parts, ignore_index=True)
    key = ["order_id", "user_id", "item_id", "timestamp"]
    report = {
        "source_files": [p.name for p in files],
        "raw_rows": int(len(frame)),
        "exact_semantic_duplicate_rows": int(frame.duplicated(key, keep=False).sum()),
        "duplicate_rows_beyond_first": int(frame.duplicated(key).sum()),
    }
    return frame, report


def load_prime_pantry(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load Amazon review records; reviews remain events, never inferred orders."""
    ds = config["dataset"]
    path = Path(ds["input_path"])
    if not path.exists():
        raise FileNotFoundError(f"Prime Pantry input not found: {path}")
    compression = "gzip" if path.suffix == ".gz" else "infer"
    raw = pd.read_json(path, lines=True, compression=compression)
    col = ds["columns"]
    required = [col[k] for k in ("user_id", "item_id", "timestamp", "rating")]
    _require_columns(raw, required, path)
    timestamp = pd.to_datetime(
        raw[col["timestamp"]], unit=ds.get("timestamp_unit", "s"), utc=True, errors="raise"
    )
    out = pd.DataFrame({
        "user_id": raw[col["user_id"]].astype("string"),
        "item_id": raw[col["item_id"]].astype("string"),
        "timestamp": timestamp,
        "basket_id": pd.Series(pd.NA, index=raw.index, dtype="string"),
        "order_id": pd.Series(pd.NA, index=raw.index, dtype="string"),
        "rating": pd.to_numeric(raw[col["rating"]], errors="raise"),
        "domain": ds.get("domain", "prime_pantry"),
        "source_file": path.name,
        "source_row": range(1, len(raw) + 1),
    })
    out["event_id"] = _event_ids(out, "review")
    key = ["user_id", "item_id", "timestamp", "rating"]
    duplicate_count = int(out.duplicated(key).sum())
    if ds.get("deduplicate", False):
        out = out.drop_duplicates(key, keep="first").copy()
    threshold = ds.get("positive_rating_threshold")
    if threshold is not None:
        out["is_positive"] = out["rating"] >= float(threshold)
    report = {
        "raw_rows": int(len(raw)), "rows_loaded": int(len(out)),
        "duplicate_rows_beyond_first": duplicate_count,
        "deduplication_applied": bool(ds.get("deduplicate", False)),
        "positive_rating_threshold": threshold,
    }
    columns = NORMALIZED_COLUMNS + (["is_positive"] if threshold is not None else [])
    return out[columns].reset_index(drop=True), report

