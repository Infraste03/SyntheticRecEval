from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TIFUKNN:
    """Temporal Item-Frequency User kNN model.

    Profiles are built from chronological baskets.  Newer baskets receive more
    weight both within a group and across groups.  Query users are folded in
    from their observed real history; no real/synthetic user-ID correspondence
    is assumed.
    """

    items: tuple[str, ...]
    user_ids: tuple[str, ...]
    profiles: np.ndarray
    group_size: int
    within_group_decay: float
    across_group_decay: float


def _validate_parameters(group_size: int, within: float, across: float) -> None:
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if not 0 < within <= 1 or not 0 < across <= 1:
        raise ValueError("decay parameters must lie in (0, 1]")


def temporal_profile(
    events: pd.DataFrame,
    items: Iterable[str],
    group_size: int,
    within_group_decay: float,
    across_group_decay: float,
    before=None,
) -> np.ndarray:
    """Create a deterministic TIFU profile from complete, ordered baskets."""
    _validate_parameters(group_size, within_group_decay, across_group_decay)
    required = {"order_id", "item_id", "timestamp"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"TIFU history missing columns: {sorted(missing)}")
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    if frame[list(required)].isna().any().any():
        raise ValueError("TIFU history contains null required values")
    if before is not None:
        boundary = pd.to_datetime(before, utc=True)
        if (frame.timestamp >= boundary).any():
            raise ValueError("TIFU query history must be strictly pre-query")
    integrity = frame.groupby("order_id").timestamp.nunique()
    if (integrity != 1).any():
        raise ValueError("Each TIFU basket must have exactly one timestamp")

    catalog = tuple(sorted({str(item) for item in items}))
    positions = {item: index for index, item in enumerate(catalog)}
    unknown = set(frame.item_id.astype(str)) - set(catalog)
    if unknown:
        raise ValueError(f"TIFU history contains out-of-catalog items: {sorted(unknown)[:5]}")
    profile = np.zeros(len(catalog), dtype=np.float64)
    if frame.empty:
        return profile

    baskets = []
    unique = frame.drop_duplicates(["order_id", "item_id"])
    order_times = unique[["order_id", "timestamp"]].drop_duplicates().sort_values(
        ["timestamp", "order_id"], kind="stable"
    )
    for order in order_times.itertuples(index=False):
        basket = unique[unique.order_id == order.order_id].item_id.astype(str)
        vector = np.zeros(len(catalog), dtype=np.float64)
        for item in basket:
            vector[positions[item]] = 1.0
        baskets.append(vector)

    groups = [baskets[start:start + group_size] for start in range(0, len(baskets), group_size)]
    for group_index, group in enumerate(groups):
        group_vector = np.zeros(len(catalog), dtype=np.float64)
        for position, basket in enumerate(group):
            # The last basket in each group is the most recent and has weight 1.
            group_vector += (within_group_decay ** (len(group) - 1 - position)) * basket
        group_vector /= len(group)
        group_age = len(groups) - 1 - group_index
        profile += (across_group_decay ** group_age) * group_vector
    profile /= len(groups)
    return profile


def fit_tifu_knn(
    events: pd.DataFrame,
    items: Iterable[str],
    group_size: int,
    within_group_decay: float,
    across_group_decay: float,
) -> TIFUKNN:
    required = {"user_id", "order_id", "item_id", "timestamp"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"TIFU training data missing columns: {sorted(missing)}")
    catalog = tuple(sorted({str(item) for item in items}))
    if not catalog:
        raise ValueError("TIFU catalog cannot be empty")
    users = tuple(sorted(events.user_id.astype(str).unique()))
    profiles = np.vstack([
        temporal_profile(
            events[events.user_id.astype(str) == user], catalog, group_size,
            within_group_decay, across_group_decay,
        )
        for user in users
    ])
    if not np.isfinite(profiles).all():
        raise RuntimeError("TIFU produced non-finite training profiles")
    return TIFUKNN(
        items=catalog, user_ids=users, profiles=profiles,
        group_size=int(group_size), within_group_decay=float(within_group_decay),
        across_group_decay=float(across_group_decay),
    )


def tifu_scores(
    model: TIFUKNN,
    history: pd.DataFrame,
    query_timestamp,
    neighbors: int,
    personal_weight: float,
    exclude_user_id: str | None = None,
) -> tuple[pd.Series, tuple[str, ...]]:
    if neighbors <= 0:
        raise ValueError("neighbors must be positive")
    if not 0 <= personal_weight <= 1:
        raise ValueError("personal_weight must lie in [0, 1]")
    personal, neighbor_profile, neighbor_ids = tifu_score_components(
        model, history, query_timestamp, neighbors, exclude_user_id
    )
    scores = personal_weight * personal + (1.0 - personal_weight) * neighbor_profile
    if not np.isfinite(scores).all():
        raise RuntimeError("TIFU produced non-finite scores")
    return pd.Series(scores, index=model.items, dtype=float), neighbor_ids


def tifu_score_components(
    model: TIFUKNN,
    history: pd.DataFrame,
    query_timestamp,
    neighbors: int,
    exclude_user_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Return unblended personal and collaborative score components."""
    if neighbors <= 0:
        raise ValueError("neighbors must be positive")
    personal = temporal_profile(
        history, model.items, model.group_size, model.within_group_decay,
        model.across_group_decay, before=query_timestamp,
    )
    distances = np.linalg.norm(model.profiles - personal[None, :], axis=1)
    eligible = [
        index for index, user in enumerate(model.user_ids)
        if exclude_user_id is None or user != str(exclude_user_id)
    ]
    if not eligible:
        raise ValueError("No eligible TIFU neighbours remain")
    ranked = sorted(eligible, key=lambda index: (float(distances[index]), model.user_ids[index]))
    chosen = ranked[: min(neighbors, len(ranked))]
    neighbor_profile = model.profiles[chosen].mean(axis=0)
    if not np.isfinite(personal).all() or not np.isfinite(neighbor_profile).all():
        raise RuntimeError("TIFU produced non-finite score components")
    return personal, neighbor_profile, tuple(model.user_ids[i] for i in chosen)
