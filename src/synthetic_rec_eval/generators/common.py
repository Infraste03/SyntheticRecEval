from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ACTIVITY_LABELS = ("1", "2-5", "6-20", "21+")


def activity_stratum(values: pd.Series | np.ndarray | int) -> pd.Series | str:
    def one(value: int) -> str:
        if value == 1:
            return "1"
        if value <= 5:
            return "2-5"
        if value <= 20:
            return "6-20"
        return "21+"
    if np.isscalar(values):
        return one(int(values))
    return pd.Series(values).astype(int).map(one)


def utc(value) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True)


def stable_id(prefix: str, seed: int, number: int) -> str:
    payload = f"{prefix}|{seed}|{number}".encode()
    return f"syn_{prefix}_{hashlib.sha256(payload).hexdigest()[:16]}"


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def weighted_choice_excluding(
    rng: np.random.Generator,
    values: np.ndarray,
    cumulative_probabilities: np.ndarray,
    excluded: set[str],
    additional_excluded: set[str] | None = None,
) -> str:
    additional_excluded = additional_excluded or set()
    def draw() -> str:
        index = int(np.searchsorted(cumulative_probabilities, rng.random(), side="right"))
        return str(values[min(index, len(values) - 1)])
    if not excluded and not additional_excluded:
        return draw()
    # Rejection sampling avoids allocating a catalog-sized mask for every basket
    # slot. It is exact for the target distribution conditioned on non-exclusion.
    for _ in range(64):
        candidate = draw()
        if candidate not in excluded and candidate not in additional_excluded:
            return candidate
    # Deterministic exact fallback for unusually dense exclusion sets.
    mask = ~np.isin(values, list(excluded | additional_excluded))
    if not mask.any():
        raise ValueError("Cannot sample a distinct item: all catalog items are excluded")
    available = values[mask]
    probabilities = np.diff(np.r_[0.0, cumulative_probabilities])
    weights = probabilities[mask]
    weights = weights / weights.sum()
    return str(rng.choice(available, p=weights))


def quantiles(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    if not len(array):
        return {key: float("nan") for key in ("min", "q25", "median", "q75", "max", "mean")}
    return {
        "min": float(np.min(array)), "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)), "q75": float(np.quantile(array, 0.75)),
        "max": float(np.max(array)), "mean": float(np.mean(array)),
    }


@dataclass(frozen=True)
class GeneratorRun:
    events: pd.DataFrame
    metadata: dict

