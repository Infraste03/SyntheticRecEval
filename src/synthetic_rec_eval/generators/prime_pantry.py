from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Literal

import numpy as np
import pandas as pd

from .common import GeneratorRun, activity_stratum, stable_id, utc
from .structure import (
    NeighborModel, WeightedCountSampler, choose_structural_neighbor,
    fit_day_transition_neighbors,
)


@dataclass
class PrimePantryFit:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    event_counts: np.ndarray
    event_dates: np.ndarray
    event_items: np.ndarray
    event_ratings: np.ndarray
    catalog: np.ndarray
    item_probabilities: np.ndarray
    ratings: np.ndarray
    rating_probabilities: np.ndarray
    user_profiles: pd.DataFrame
    gaps_by_stratum: dict[str, np.ndarray]
    recencies_by_stratum: dict[str, np.ndarray]
    transition_neighbors: NeighborModel | None


class PrimePantryGenerator:
    """Aggregate and behavior-aware generators for review events, never orders."""

    def __init__(
        self,
        strategy: Literal["aggregate", "behavior_aware", "structure_aware"],
        seed: int,
        transition_strength: float = 0.7,
        precomputed_transition_neighbors: NeighborModel | None = None,
    ) -> None:
        if strategy not in {"aggregate", "behavior_aware", "structure_aware"}:
            raise ValueError(f"Unknown strategy: {strategy}")
        self.strategy = strategy
        self.seed = int(seed)
        self.transition_strength = float(transition_strength)
        self.precomputed_transition_neighbors = precomputed_transition_neighbors
        self.fit_: PrimePantryFit | None = None

    def fit(self, events: pd.DataFrame, train_end) -> "PrimePantryGenerator":
        required = {"user_id", "item_id", "timestamp", "rating"}
        missing = required - set(events.columns)
        if missing:
            raise ValueError(f"Prime Pantry training data missing columns: {sorted(missing)}")
        frame = events.copy()
        frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
        end = utc(train_end)
        if frame.empty or frame.timestamp.max() > end:
            raise ValueError("Empty training data or event after train_end (temporal leakage)")
        counts = frame.groupby("user_id").size().rename("event_count")
        dates = frame.groupby("user_id").timestamp.agg(["min", "max"])
        profiles = pd.concat([counts, dates], axis=1).reset_index()
        profiles["stratum"] = activity_stratum(profiles.event_count).values
        profiles["recency_days"] = (end - profiles["max"]).dt.days
        rating_means = frame.groupby("user_id").rating.mean()
        profiles["rating_mean"] = profiles.user_id.map(rating_means)
        ordered = frame.sort_values(["user_id", "timestamp", "event_id"])
        ordered["gap_days"] = ordered.groupby("user_id").timestamp.diff().dt.days
        ordered["stratum"] = ordered.user_id.map(profiles.set_index("user_id").stratum)
        global_gaps = ordered.gap_days.dropna().astype(int).to_numpy()
        if not len(global_gaps):
            global_gaps = np.array([1], dtype=int)
        global_recencies = profiles.recency_days.astype(int).to_numpy()
        gaps_by, recencies_by = {}, {}
        for label in ("1", "2-5", "6-20", "21+"):
            gaps = ordered.loc[ordered.stratum == label, "gap_days"].dropna().astype(int).to_numpy()
            rec = profiles.loc[profiles.stratum == label, "recency_days"].astype(int).to_numpy()
            gaps_by[label] = gaps if len(gaps) else global_gaps
            recencies_by[label] = rec if len(rec) else global_recencies
        popularity = frame.item_id.value_counts()
        rating_counts = frame.rating.value_counts().sort_index()
        self.fit_ = PrimePantryFit(
            train_start=frame.timestamp.min(), train_end=end,
            event_counts=counts.astype(int).to_numpy(), event_dates=frame.timestamp.to_numpy(),
            event_items=frame.item_id.astype(str).to_numpy(),
            event_ratings=frame.rating.astype(float).to_numpy(),
            catalog=popularity.index.astype(str).to_numpy(),
            item_probabilities=(popularity / popularity.sum()).to_numpy(dtype=float),
            ratings=rating_counts.index.to_numpy(dtype=float),
            rating_probabilities=(rating_counts / rating_counts.sum()).to_numpy(dtype=float),
            user_profiles=profiles, gaps_by_stratum=gaps_by,
            recencies_by_stratum=recencies_by,
            transition_neighbors=(
                self.precomputed_transition_neighbors
                if self.strategy == "structure_aware" and self.precomputed_transition_neighbors is not None
                else fit_day_transition_neighbors(frame)
                if self.strategy == "structure_aware" else None
            ),
        )
        return self

    def _dates(
        self, fit: PrimePantryFit, rng, count: int, stratum: str,
        recency_days: float | None = None,
    ) -> list[pd.Timestamp]:
        if self.strategy == "aggregate":
            return sorted(pd.to_datetime(rng.choice(fit.event_dates, count), utc=True).tolist())
        recency = int(recency_days) if recency_days is not None else int(
            rng.choice(fit.recencies_by_stratum[stratum])
        )
        last = max(fit.train_end - pd.Timedelta(days=max(recency, 0)), fit.train_start)
        if count == 1:
            return [last]
        gaps = np.maximum(rng.choice(fit.gaps_by_stratum[stratum], count - 1).astype(int), 0)
        backward = np.r_[0, np.cumsum(gaps[::-1])]
        available = max((last - fit.train_start).days, 0)
        if backward[-1] > available and backward[-1] > 0:
            backward = np.rint(backward * available / backward[-1]).astype(int)
        return sorted(max(last - pd.Timedelta(days=int(x)), fit.train_start) for x in backward)

    def generate(self) -> GeneratorRun:
        if self.fit_ is None:
            raise RuntimeError("Call fit before generate")
        fit = self.fit_
        rng = np.random.default_rng(self.seed)
        counts = rng.permutation(fit.event_counts)
        users = pd.DataFrame({
            "user_id": [stable_id("user", self.seed, i) for i in range(len(counts))],
            "event_count": counts.astype(int),
        })
        users["stratum"] = activity_stratum(users.event_count).values
        users["recency_days"] = np.nan
        users["rating_mean"] = float(np.average(fit.ratings, weights=fit.rating_probabilities))
        if self.strategy in {"behavior_aware", "structure_aware"}:
            for label in users.stratum.unique():
                synthetic_index = users.index[users.stratum == label].to_numpy()
                synthetic_index = synthetic_index[np.argsort(users.loc[synthetic_index, "event_count"])]
                profiles = fit.user_profiles[fit.user_profiles.stratum == label].sort_values(
                    "event_count"
                )
                if len(profiles) != len(synthetic_index):
                    raise AssertionError("Activity-stratum profile cardinality changed")
                users.loc[synthetic_index, "recency_days"] = profiles.recency_days.to_numpy()
                users.loc[synthetic_index, "rating_mean"] = profiles.rating_mean.to_numpy()
        rows, event_number = [], 0
        aggregate_dates = iter(pd.to_datetime(rng.permutation(fit.event_dates), utc=True).tolist())
        sampler = None
        if self.strategy == "structure_aware":
            item_counts = pd.Series(fit.event_items).value_counts()
            sampler = WeightedCountSampler(
                item_counts.index.astype(str).to_numpy(), item_counts.to_numpy(dtype=int)
            )
        for user in users.itertuples(index=False):
            dates = (
                sorted(next(aggregate_dates) for _ in range(int(user.event_count)))
                if self.strategy == "aggregate"
                else self._dates(
                    fit, rng, int(user.event_count), user.stratum, user.recency_days
                )
            )
            if self.strategy in {"behavior_aware", "structure_aware"}:
                distance = np.abs(fit.ratings - float(user.rating_mean))
                rating_weights = fit.rating_probabilities * np.exp(-distance)
                rating_weights /= rating_weights.sum()
            else:
                rating_weights = fit.rating_probabilities
            previous_day_items: set[str] = set()
            for date, same_date_iterator in groupby(dates):
                same_date_count = sum(1 for _ in same_date_iterator)
                current_items = []
                for _ in range(same_date_count):
                    item = ""
                    if self.strategy == "structure_aware":
                        candidate = None
                        if (
                            previous_day_items
                            and rng.random() < self.transition_strength
                            and fit.transition_neighbors is not None
                        ):
                            candidate = choose_structural_neighbor(
                                rng, fit.transition_neighbors, previous_day_items,
                                lambda value: sampler.remaining(value) > 0,
                            )
                        item = sampler.take(candidate) if candidate is not None else sampler.draw(rng)
                        current_items.append(item)
                    rows.append({
                        "user_id": user.user_id,
                        "item_id": item,
                        "timestamp": date,
                        "event_id": stable_id("event", self.seed, event_number),
                        "basket_id": pd.NA, "order_id": pd.NA,
                        "rating_score": float(rng.choice(fit.ratings, p=rating_weights)),
                        "domain": "prime_pantry_synthetic",
                    })
                    event_number += 1
                if self.strategy == "structure_aware":
                    previous_day_items = set(current_items)
        events = pd.DataFrame(rows)
        if self.strategy == "structure_aware":
            if int(sampler.counts.sum()) != 0:
                raise AssertionError("Structure-aware item budget was not exhausted")
        else:
            events["item_id"] = rng.permutation(fit.event_items)
        exact_ratings = np.sort(fit.event_ratings)
        if self.strategy == "aggregate":
            events["rating"] = rng.permutation(exact_ratings)
        else:
            # Rank matching preserves the exact global rating marginal while retaining
            # the heterogeneous user-level rating tendencies generated above.
            ranking = np.argsort(events.rating_score.to_numpy(), kind="stable")
            assigned = np.empty(len(events), dtype=float)
            assigned[ranking] = exact_ratings
            events["rating"] = assigned
        events = events.drop(columns="rating_score")
        events["basket_id"] = events.basket_id.astype("string")
        events["order_id"] = events.order_id.astype("string")
        metadata = {
            "generator": f"prime_pantry_{self.strategy}", "seed": self.seed,
            "fit_window": {"start": str(fit.train_start), "end": str(fit.train_end)},
            "fitted_on": {"users": len(fit.event_counts), "events": int(fit.event_counts.sum()),
                          "items": len(fit.catalog)},
            "new_synthetic_user_ids": True, "real_catalog_ids_retained": True,
            "reviews_are_not_orders": True,
            "transition_strength": (
                self.transition_strength if self.strategy == "structure_aware" else None
            ),
            "transition_neighbor_top_k": 50 if self.strategy == "structure_aware" else None,
        }
        return GeneratorRun(events=events, metadata=metadata)

