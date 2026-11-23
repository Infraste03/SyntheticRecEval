from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .common import GeneratorRun, activity_stratum, stable_id, utc
from .structure import (
    NeighborModel, choose_coherent_basket_neighbor, choose_structural_neighbor,
    fit_basket_neighbors,
)


def _validate_training(events: pd.DataFrame, train_end) -> pd.DataFrame:
    required = {"user_id", "item_id", "timestamp", "order_id"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"B2B training data missing columns: {sorted(missing)}")
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    if frame.empty:
        raise ValueError("Cannot fit a generator on empty training data")
    if frame.timestamp.max() > utc(train_end):
        raise ValueError("Training data contain events after train_end (temporal leakage)")
    checks = frame.groupby("order_id").agg(users=("user_id", "nunique"), dates=("timestamp", "nunique"))
    if ((checks.users != 1) | (checks.dates != 1)).any():
        raise ValueError("Each ORDER_ID must map to exactly one user and date")
    return frame


def _normalize_maturity_by_user(
    orders: pd.DataFrame, catalog_size: int, apply_maturity: bool
) -> tuple[pd.DataFrame, float]:
    """Keep timing modulation neutral for each user's expected repeat count."""
    normalized = orders.copy()
    normalized["eligible_repeat_slots"] = 0
    normalized["maturity_normalization_factor"] = 1.0
    for _user_id, user_orders in normalized.groupby("user_id", sort=False):
        prior_capacity = 0
        for _date, same_day in user_orders.groupby("timestamp", sort=True):
            eligible = np.minimum(same_day.basket_size.to_numpy(), prior_capacity)
            normalized.loc[same_day.index, "eligible_repeat_slots"] = eligible
            prior_capacity = min(
                catalog_size, prior_capacity + int(same_day.basket_size.sum())
            )
        if apply_maturity:
            user_index = user_orders.index
            weights = normalized.loc[user_index, "eligible_repeat_slots"].to_numpy(dtype=float)
            multipliers = normalized.loc[user_index, "maturity_multiplier"].to_numpy(dtype=float)
            weight_sum = float(weights.sum())
            factor = float(np.dot(weights, multipliers) / weight_sum) if weight_sum else 1.0
            if factor > 0:
                normalized.loc[user_index, "repeat_probability"] /= factor
                normalized.loc[user_index, "maturity_normalization_factor"] = factor
    expected_repeats = float(np.sum(
        normalized.eligible_repeat_slots.to_numpy(dtype=float)
        * normalized.repeat_probability.to_numpy(dtype=float)
    ))
    return normalized, expected_repeats


def _pool_short_history_profiles(
    profiles: pd.DataFrame, strength: float, max_orders: int,
) -> pd.DataFrame:
    """Shrink sparse behavioral profiles toward their activity-stratum center.

    The reliability weight ``n / (n + strength)`` is interpretable as partial
    pooling: profiles supported by few orders borrow more information from the
    stratum, while profiles above ``max_orders`` are unchanged.  Only behavioral
    parameters are pooled; activity counts and identifiers are never modified.
    """
    pooled = profiles.copy()
    if strength <= 0:
        return pooled
    columns = ["smoothed_repeat_rate", "recency_days", "history_span_days"]
    # Real recency/span columns are integer-valued. Pooling intentionally yields
    # fractional expectations, so promote before assignment (pandas >=2.2 rejects
    # implicit lossy writes into int64 columns).
    pooled[columns] = pooled[columns].astype(float)
    eligible = pooled.order_count <= int(max_orders)
    for label, group in pooled[eligible].groupby("stratum", sort=False):
        centers = group[columns].median()
        weights = group.order_count.astype(float) / (
            group.order_count.astype(float) + float(strength)
        )
        pooled.loc[group.index, columns] = (
            group[columns].mul(weights, axis=0)
            + centers.to_numpy(dtype=float) * (1.0 - weights.to_numpy())[:, None]
        )
    pooled["smoothed_repeat_rate"] = pooled.smoothed_repeat_rate.clip(0.0, 1.0)
    pooled["recency_days"] = pooled.recency_days.clip(lower=0.0)
    pooled["history_span_days"] = pooled.history_span_days.clip(lower=0.0)
    return pooled


@dataclass
class B2BFit:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    order_counts: np.ndarray
    order_dates: np.ndarray
    basket_sizes: np.ndarray
    catalog: np.ndarray
    item_probabilities: np.ndarray
    item_cdf: np.ndarray
    target_repeat_rate: float
    user_profiles: pd.DataFrame
    gap_days_by_stratum: dict[str, np.ndarray]
    recency_days_by_stratum: dict[str, np.ndarray]
    basket_sizes_by_stratum: dict[str, np.ndarray]
    repeat_gap_days_by_stratum: dict[str, np.ndarray]
    repeat_gap_bin_edges: np.ndarray
    repeat_gap_bin_probabilities_by_stratum: dict[str, np.ndarray]
    repeat_position_multipliers_by_stratum: dict[str, np.ndarray]
    basket_neighbors: NeighborModel | None


class B2BGenerator:
    """Interpretable empirical B2B generator for aggregate or behavior-aware ablation."""

    def __init__(
        self,
        strategy: Literal["aggregate", "behavior_aware", "structure_aware"],
        seed: int,
        repeat_prior_strength: float = 5.0,
        cooccurrence_strength: float = 0.7,
        basket_coherence_strength: float = 1.5,
        repeat_structure_candidate_dates: int = 12,
        basket_neighbor_min_user_support: int = 1,
        short_history_pooling_strength: float = 0.0,
        short_history_max_orders: int = 5,
        marginal_popularity_strength: float = 0.0,
        precomputed_basket_neighbors: NeighborModel | None = None,
    ) -> None:
        if strategy not in {"aggregate", "behavior_aware", "structure_aware"}:
            raise ValueError(f"Unknown strategy: {strategy}")
        self.strategy = strategy
        self.seed = int(seed)
        self.repeat_prior_strength = float(repeat_prior_strength)
        self.cooccurrence_strength = float(cooccurrence_strength)
        self.basket_coherence_strength = float(basket_coherence_strength)
        self.repeat_structure_candidate_dates = int(repeat_structure_candidate_dates)
        self.basket_neighbor_min_user_support = int(basket_neighbor_min_user_support)
        self.short_history_pooling_strength = float(short_history_pooling_strength)
        self.short_history_max_orders = int(short_history_max_orders)
        self.marginal_popularity_strength = float(marginal_popularity_strength)
        if self.repeat_structure_candidate_dates < 1:
            raise ValueError("repeat_structure_candidate_dates must be positive")
        if self.basket_neighbor_min_user_support < 1:
            raise ValueError("basket_neighbor_min_user_support must be positive")
        if self.short_history_pooling_strength < 0:
            raise ValueError("short_history_pooling_strength cannot be negative")
        if self.short_history_max_orders < 1:
            raise ValueError("short_history_max_orders must be positive")
        if self.marginal_popularity_strength < 0:
            raise ValueError("marginal_popularity_strength cannot be negative")
        if self.marginal_popularity_strength > 0 and strategy != "structure_aware":
            raise ValueError(
                "marginal_popularity_strength is available only for structure_aware"
            )
        self.precomputed_basket_neighbors = precomputed_basket_neighbors
        self.fit_: B2BFit | None = None

    def fit(self, events: pd.DataFrame, train_end) -> "B2BGenerator":
        frame = _validate_training(events, train_end)
        order_items = frame[["order_id", "user_id", "item_id", "timestamp"]].drop_duplicates(
            ["order_id", "item_id"]
        )
        orders = order_items.groupby("order_id", as_index=False).agg(
            user_id=("user_id", "first"), timestamp=("timestamp", "first"),
            basket_size=("item_id", "nunique"),
        )
        order_counts = orders.groupby("user_id").size().rename("order_count")
        first_item_date = order_items.groupby(["user_id", "item_id"])["timestamp"].transform("min")
        order_items = order_items.assign(is_repeat=order_items.timestamp > first_item_date)
        repeat = order_items.groupby("user_id").agg(
            repeat_pairs=("is_repeat", "sum"), item_pairs=("is_repeat", "size")
        )
        user_dates = orders.groupby("user_id").timestamp.agg(first_date="min", last_date="max")
        profiles = pd.concat([order_counts, repeat, user_dates], axis=1).reset_index()
        profiles["stratum"] = activity_stratum(profiles.order_count).values
        global_rate = float(order_items.is_repeat.mean())
        alpha = max(global_rate * self.repeat_prior_strength, 1e-6)
        beta = max((1 - global_rate) * self.repeat_prior_strength, 1e-6)
        profiles["smoothed_repeat_rate"] = (
            profiles.repeat_pairs + alpha
        ) / (profiles.item_pairs + alpha + beta)
        end = utc(train_end)
        profiles["recency_days"] = (end - profiles.last_date).dt.days
        profiles["history_span_days"] = (profiles.last_date - profiles.first_date).dt.days

        sorted_orders = orders.sort_values(["user_id", "timestamp", "order_id"])
        sorted_orders["gap_days"] = sorted_orders.groupby("user_id").timestamp.diff().dt.days
        strata = profiles.set_index("user_id").stratum
        sorted_orders["stratum"] = sorted_orders.user_id.map(strata)
        global_gaps = sorted_orders.gap_days.dropna().astype(int).to_numpy()
        if not len(global_gaps):
            global_gaps = np.array([1], dtype=int)
        global_recencies = profiles.recency_days.astype(int).to_numpy()
        global_baskets = orders.basket_size.astype(int).to_numpy()
        repeat_dates = order_items[["user_id", "item_id", "timestamp"]].drop_duplicates().sort_values(
            ["user_id", "item_id", "timestamp"]
        )
        repeat_dates["repeat_gap_days"] = repeat_dates.groupby(
            ["user_id", "item_id"]
        ).timestamp.diff().dt.days
        repeat_dates["stratum"] = repeat_dates.user_id.map(strata)
        global_repeat_gaps = repeat_dates.repeat_gap_days.dropna().astype(int).to_numpy()
        if not len(global_repeat_gaps):
            global_repeat_gaps = global_gaps
        # Fixed, interpretable calendar bins avoid fitting arbitrary cut-points to
        # this one dataset.  Only the probability mass inside the bins is learned.
        repeat_gap_bin_edges = np.array(
            [0, 7, 30, 60, 90, 120, 180, 365, 730, np.inf], dtype=float
        )
        position_pairs = order_items.merge(
            orders[["order_id", "user_id", "timestamp"]],
            on=["order_id", "user_id", "timestamp"], how="left", validate="many_to_one",
        ).sort_values(["user_id", "timestamp", "order_id"])
        position_pairs["order_position"] = position_pairs.groupby("user_id").order_id.transform(
            lambda values: pd.factorize(values, sort=False)[0]
        )
        user_last_position = position_pairs.groupby("user_id").order_position.transform("max")
        relative_position = position_pairs.order_position / user_last_position.replace(0, 1)
        position_pairs["position_bin"] = np.minimum(
            np.floor(relative_position * 4).astype(int), 3
        )
        position_pairs["stratum"] = position_pairs.user_id.map(strata)

        gaps_by, recencies_by, baskets_by, repeat_gaps_by = {}, {}, {}, {}
        repeat_gap_probabilities_by = {}
        repeat_position_multipliers_by = {}
        for label in ("1", "2-5", "6-20", "21+"):
            gaps = sorted_orders.loc[sorted_orders.stratum == label, "gap_days"].dropna().astype(int).to_numpy()
            rec = profiles.loc[profiles.stratum == label, "recency_days"].astype(int).to_numpy()
            baskets = sorted_orders.loc[sorted_orders.stratum == label, "basket_size"].astype(int).to_numpy()
            gaps_by[label] = gaps if len(gaps) else global_gaps
            recencies_by[label] = rec if len(rec) else global_recencies
            baskets_by[label] = baskets if len(baskets) else global_baskets
            repeat_gaps = repeat_dates.loc[
                repeat_dates.stratum == label, "repeat_gap_days"
            ].dropna().astype(int).to_numpy()
            repeat_gaps_by[label] = repeat_gaps if len(repeat_gaps) else global_repeat_gaps
            gap_bins = np.searchsorted(
                repeat_gap_bin_edges[1:], repeat_gaps_by[label], side="left"
            )
            histogram = np.bincount(
                gap_bins, minlength=len(repeat_gap_bin_edges) - 1
            )
            repeat_gap_probabilities_by[label] = histogram / histogram.sum()
            position_subset = position_pairs[position_pairs.stratum == label]
            baseline = float(position_subset.is_repeat.mean())
            position_rates = position_subset.groupby("position_bin").is_repeat.mean().reindex(
                range(4), fill_value=baseline
            )
            if baseline > 0:
                multipliers = (position_rates / baseline).clip(0.1, 4.0).to_numpy(dtype=float)
            else:
                multipliers = np.ones(4, dtype=float)
            repeat_position_multipliers_by[label] = multipliers

        popularity = order_items.item_id.value_counts()
        self.fit_ = B2BFit(
            train_start=frame.timestamp.min(), train_end=end,
            order_counts=order_counts.astype(int).to_numpy(),
            order_dates=orders.timestamp.to_numpy(), basket_sizes=global_baskets,
            catalog=popularity.index.astype(str).to_numpy(),
            item_probabilities=(popularity / popularity.sum()).to_numpy(dtype=float),
            item_cdf=np.cumsum((popularity / popularity.sum()).to_numpy(dtype=float)),
            target_repeat_rate=global_rate, user_profiles=profiles,
            gap_days_by_stratum=gaps_by, recency_days_by_stratum=recencies_by,
            basket_sizes_by_stratum=baskets_by,
            repeat_gap_days_by_stratum=repeat_gaps_by,
            repeat_gap_bin_edges=repeat_gap_bin_edges,
            repeat_gap_bin_probabilities_by_stratum=repeat_gap_probabilities_by,
            repeat_position_multipliers_by_stratum=repeat_position_multipliers_by,
            basket_neighbors=(
                self.precomputed_basket_neighbors
                if self.strategy == "structure_aware" and self.precomputed_basket_neighbors is not None
                else fit_basket_neighbors(
                    order_items,
                    min_user_support=self.basket_neighbor_min_user_support,
                )
                if self.strategy == "structure_aware"
                else None
            ),
        )
        return self

    def _require_fit(self) -> B2BFit:
        if self.fit_ is None:
            raise RuntimeError("Call fit before generate")
        return self.fit_

    def _synthetic_users(self, fit: B2BFit, rng: np.random.Generator) -> pd.DataFrame:
        counts = rng.permutation(fit.order_counts)
        users = pd.DataFrame({
            "user_id": [stable_id("user", self.seed, i) for i in range(len(counts))],
            "order_count": counts.astype(int),
        })
        users["stratum"] = activity_stratum(users.order_count).values
        if self.strategy == "aggregate":
            users["repeat_probability"] = fit.target_repeat_rate
            users["recency_days"] = pd.NA
            users["history_span_days"] = pd.NA
        else:
            users["repeat_probability"] = np.nan
            users["recency_days"] = np.nan
            users["history_span_days"] = np.nan
            # Rank matching within activity strata preserves the empirical joint
            # distribution of activity, recency, and repeat propensity.
            for label in users.stratum.unique():
                synthetic_index = users.index[users.stratum == label].to_numpy()
                synthetic_index = synthetic_index[np.argsort(users.loc[synthetic_index, "order_count"])]
                profiles = fit.user_profiles[fit.user_profiles.stratum == label].sort_values(
                    "order_count"
                )
                profiles = _pool_short_history_profiles(
                    profiles,
                    strength=self.short_history_pooling_strength,
                    max_orders=self.short_history_max_orders,
                )
                if len(profiles) != len(synthetic_index):
                    raise AssertionError("Activity-stratum profile cardinality changed")
                users.loc[synthetic_index, "repeat_probability"] = profiles.smoothed_repeat_rate.to_numpy()
                users.loc[synthetic_index, "recency_days"] = profiles.recency_days.to_numpy()
                users.loc[synthetic_index, "history_span_days"] = profiles.history_span_days.to_numpy()
        return users

    def _dates_for_user(
        self, fit: B2BFit, rng: np.random.Generator, order_count: int, stratum: str,
        recency_days: float | None = None, history_span_days: float | None = None,
    ) -> list[pd.Timestamp]:
        if self.strategy == "aggregate":
            chosen = rng.choice(fit.order_dates, size=order_count, replace=True)
            return sorted(pd.to_datetime(chosen, utc=True).tolist())
        recency = int(recency_days) if recency_days is not None else int(
            rng.choice(fit.recency_days_by_stratum[stratum])
        )
        last_date = fit.train_end - pd.Timedelta(days=max(recency, 0))
        if order_count == 1:
            return [max(last_date, fit.train_start)]
        gaps = rng.choice(fit.gap_days_by_stratum[stratum], size=order_count - 1, replace=True)
        gaps = np.maximum(gaps.astype(int), 0)
        target_span = (
            min(int(history_span_days), max((last_date - fit.train_start).days, 0))
            if history_span_days is not None
            else max((last_date - fit.train_start).days, 0)
        )
        if gaps.sum() == 0:
            gaps = np.ones_like(gaps)
        scaled_gaps = gaps * target_span / gaps.sum()
        backward = np.r_[0, np.cumsum(scaled_gaps[::-1])]
        backward = np.rint(backward).astype(int)
        backward[-1] = target_span
        dates = [last_date - pd.Timedelta(days=int(value)) for value in backward]
        return sorted(max(date, fit.train_start) for date in dates)

    def generate(self) -> GeneratorRun:
        fit = self._require_fit()
        rng = np.random.default_rng(self.seed)
        users = self._synthetic_users(fit, rng)
        order_rows = []
        order_number = 0
        aggregate_baskets = rng.permutation(fit.basket_sizes)
        aggregate_dates = iter(pd.to_datetime(rng.permutation(fit.order_dates), utc=True).tolist())
        behavior_baskets = {
            label: iter(rng.permutation(values).astype(int).tolist())
            for label, values in fit.basket_sizes_by_stratum.items()
        }
        basket_cursor = 0
        for user in users.itertuples(index=False):
            dates = (
                sorted(next(aggregate_dates) for _ in range(user.order_count))
                if self.strategy == "aggregate"
                else self._dates_for_user(
                    fit, rng, user.order_count, user.stratum, user.recency_days,
                    user.history_span_days,
                )
            )
            denominator = max(len(dates) - 1, 1)
            for position, date in enumerate(dates):
                if self.strategy == "aggregate":
                    basket_size = int(aggregate_baskets[basket_cursor])
                else:
                    basket_size = next(behavior_baskets[user.stratum])
                basket_cursor += 1
                order_rows.append({
                    "user_id": user.user_id, "timestamp": date,
                    "order_id": stable_id("order", self.seed, order_number),
                    "basket_size": min(basket_size, len(fit.catalog)),
                    "repeat_probability": float(user.repeat_probability),
                    "position_bin": min(int(4 * position / denominator), 3),
                    "stratum": user.stratum,
                })
                order_number += 1
        orders = pd.DataFrame(order_rows).sort_values(
            ["user_id", "timestamp", "order_id"], ignore_index=True
        )
        orders["maturity_multiplier"] = 1.0
        if self.strategy in {"behavior_aware", "structure_aware"}:
            orders["maturity_multiplier"] = [
                fit.repeat_position_multipliers_by_stratum[stratum][position]
                for stratum, position in zip(orders.stratum, orders.position_bin)
            ]
            orders["repeat_probability"] *= orders.maturity_multiplier
        orders, expected_repeats = _normalize_maturity_by_user(
            orders, len(fit.catalog),
            apply_maturity=self.strategy in {"behavior_aware", "structure_aware"},
        )
        target_repeats = fit.target_repeat_rate * float(orders.basket_size.sum())
        calibration = target_repeats / expected_repeats if expected_repeats > 0 else 1.0
        orders["repeat_probability"] = np.clip(
            orders.repeat_probability * calibration, 0, 1
        )

        event_rows = []
        event_number = 0
        coverage_queue = rng.permutation(fit.catalog).astype(str).tolist()
        globally_seen: set[str] = set()
        globally_scheduled: set[str] = set()
        total_slots = int(orders.basket_size.sum())
        assigned_slots = 0
        target_item_counts = {
            str(item): float(total_slots * probability)
            for item, probability in zip(fit.catalog, fit.item_probabilities)
        }
        generated_item_counts = {str(item): 0 for item in fit.catalog}

        def marginal_multiplier(item: str) -> float:
            """Smoothly favor items below their real marginal-frequency target."""
            if self.marginal_popularity_strength <= 0:
                return 1.0
            target = target_item_counts[str(item)]
            observed = generated_item_counts[str(item)]
            ratio = (target + 1.0) / (observed + 1.0)
            return float(ratio ** self.marginal_popularity_strength)

        def marginal_choice(candidates: set[str] | list[str]) -> str:
            ordered = np.array(sorted(map(str, candidates)), dtype=object)
            weights = np.array([
                marginal_multiplier(str(item)) for item in ordered
            ], dtype=float)
            return str(rng.choice(ordered, p=weights / weights.sum()))
        interval_bin_counts = {
            label: np.zeros(len(fit.repeat_gap_bin_edges) - 1, dtype=int)
            for label in fit.repeat_gap_days_by_stratum
        }
        for user_id, user_orders in orders.groupby("user_id", sort=False):
            prior_counts: dict[str, int] = {}
            prior_list: list[str] = []
            prior_occurrences: list[str] = []
            prior_last_date: dict[str, pd.Timestamp] = {}
            last_date_buckets: dict[pd.Timestamp, set[str]] = {}
            sorted_last_dates: list[pd.Timestamp] = []
            unseen_list = fit.catalog.astype(str).tolist()
            unseen_position = {item: index for index, item in enumerate(unseen_list)}

            def remove_unseen(item: str) -> None:
                index = unseen_position.pop(item, None)
                if index is None:
                    return
                last = unseen_list.pop()
                if index < len(unseen_list):
                    unseen_list[index] = last
                    unseen_position[last] = index

            def draw_explore(selected_items: set[str]) -> str:
                def draw_coverage() -> str | None:
                    deferred: list[str] = []
                    while coverage_queue:
                        candidate = coverage_queue.pop()
                        if candidate in globally_scheduled:
                            continue
                        if (
                            candidate in unseen_position
                            and candidate not in selected_items
                        ):
                            # Keep temporarily ineligible tokens for other users
                            # instead of silently discarding catalog coverage.
                            coverage_queue[0:0] = deferred
                            return candidate
                        deferred.append(candidate)
                    coverage_queue.extend(deferred)
                    return None

                if self.strategy != "structure_aware":
                    coverage = draw_coverage()
                    if coverage is not None:
                        return coverage
                remaining_slots = max(total_slots - assigned_slots, 1)
                remaining_catalog = len(fit.catalog) - len(globally_scheduled)
                if self.strategy == "structure_aware" and remaining_catalog >= remaining_slots:
                    coverage = draw_coverage()
                    if coverage is not None:
                        return coverage
                if self.strategy == "structure_aware" and selected_items:
                    expected_explore_slots = max(
                        remaining_slots * max(1.0 - fit.target_repeat_rate, 0.05), 1.0
                    )
                    coverage_probability = min(
                        1.0, 1.1 * remaining_catalog / expected_explore_slots
                    )
                    if rng.random() < coverage_probability:
                        coverage = draw_coverage()
                        if coverage is not None:
                            return coverage
                if (
                    self.strategy == "structure_aware"
                    and selected_items
                    and rng.random() < self.cooccurrence_strength
                    and fit.basket_neighbors is not None
                ):
                    candidate = choose_coherent_basket_neighbor(
                        rng, fit.basket_neighbors, selected_items,
                        lambda value: value in unseen_position and value not in selected_items,
                        coherence_strength=self.basket_coherence_strength,
                        candidate_multiplier=(
                            marginal_multiplier
                            if self.marginal_popularity_strength > 0 else None
                        ),
                    )
                    if candidate is not None:
                        return candidate
                if self.strategy == "structure_aware":
                    # Coverage is primarily supplied by basket anchors.  It is a
                    # fallback for later slots so it cannot routinely destroy
                    # the internal structure just created.
                    coverage = draw_coverage()
                    if coverage is not None:
                        return coverage
                if unseen_list:
                    for _attempt in range(32):
                        index = int(np.searchsorted(fit.item_cdf, rng.random(), side="right"))
                        candidate = str(fit.catalog[min(index, len(fit.catalog) - 1)])
                        if candidate in unseen_position and candidate not in selected_items:
                            return candidate
                    for _attempt in range(32):
                        candidate = unseen_list[int(rng.integers(len(unseen_list)))]
                        if candidate not in selected_items:
                            return candidate
                # Catalog exhaustion is possible only for extremely active users.
                for _attempt in range(64):
                    index = int(np.searchsorted(fit.item_cdf, rng.random(), side="right"))
                    candidate = str(fit.catalog[min(index, len(fit.catalog) - 1)])
                    if candidate not in selected_items:
                        return candidate
                return next(item for item in fit.catalog if item not in selected_items)

            def update_last_date(item: str, new_date: pd.Timestamp) -> None:
                old_date = prior_last_date.get(item)
                if old_date is not None:
                    bucket = last_date_buckets[old_date]
                    bucket.remove(item)
                    if not bucket:
                        del last_date_buckets[old_date]
                        sorted_last_dates.pop(bisect.bisect_left(sorted_last_dates, old_date))
                if new_date not in last_date_buckets:
                    last_date_buckets[new_date] = set()
                    bisect.insort(sorted_last_dates, new_date)
                last_date_buckets[new_date].add(item)
                prior_last_date[item] = new_date

            def calibrated_gap_item(
                current_date: pd.Timestamp, stratum: str, selected_items: set[str]
            ) -> tuple[str, int]:
                """Choose a feasible repeat while balancing empirical gap bins.

                A sampled target followed by an unconstrained nearest-neighbour
                lookup systematically favours short gaps.  Here the empirical bin
                distribution supplies quotas, while the order calendar determines
                which gaps are actually feasible at this point in the sequence.
                """
                probabilities = fit.repeat_gap_bin_probabilities_by_stratum[stratum]
                counts = interval_bin_counts[stratum]
                desired = probabilities * (counts.sum() + 1)
                empirical = fit.repeat_gap_days_by_stratum[stratum]
                deficits = desired - counts
                preferred = np.flatnonzero(probabilities > 0)
                fallback = np.flatnonzero(probabilities == 0)
                bin_order = np.r_[
                    preferred[np.argsort(-deficits[preferred], kind="stable")],
                    fallback,
                ]
                for selected_bin_value in bin_order:
                    selected_bin = int(selected_bin_value)
                    lower = float(fit.repeat_gap_bin_edges[selected_bin])
                    upper = float(fit.repeat_gap_bin_edges[selected_bin + 1])
                    earliest = (
                        current_date - pd.Timedelta(days=int(upper))
                        if np.isfinite(upper) else fit.train_start
                    )
                    latest = current_date - pd.Timedelta(days=int(lower))
                    left = bisect.bisect_left(sorted_last_dates, earliest)
                    right = bisect.bisect_left(sorted_last_dates, latest)
                    if left >= right:
                        continue
                    in_bin = empirical[(empirical > lower) & (empirical <= upper)]
                    target_gap = int(rng.choice(in_bin if len(in_bin) else empirical))
                    target_date = current_date - pd.Timedelta(days=target_gap)
                    insertion = min(
                        max(bisect.bisect_left(sorted_last_dates, target_date), left),
                        right - 1,
                    )
                    lower_index, upper_index = insertion - 1, insertion
                    candidate_records: list[tuple[pd.Timestamp, set[str]]] = []
                    while lower_index >= left or upper_index < right:
                        if lower_index < left:
                            date_index, upper_index = upper_index, upper_index + 1
                        elif upper_index >= right:
                            date_index, lower_index = lower_index, lower_index - 1
                        elif abs((sorted_last_dates[lower_index] - target_date).days) <= abs(
                            (sorted_last_dates[upper_index] - target_date).days
                        ):
                            date_index, lower_index = lower_index, lower_index - 1
                        else:
                            date_index, upper_index = upper_index, upper_index + 1
                        candidate_date = sorted_last_dates[date_index]
                        eligible_items = last_date_buckets[candidate_date] - selected_items
                        if not eligible_items:
                            continue
                        joint_selection = (
                            self.strategy == "structure_aware"
                            and bool(selected_items)
                            and fit.basket_neighbors is not None
                        )
                        if not joint_selection:
                            item = (
                                marginal_choice(eligible_items)
                                if self.marginal_popularity_strength > 0
                                else sorted(eligible_items)[
                                    int(rng.integers(len(eligible_items)))
                                ]
                            )
                            interval_bin_counts[stratum][selected_bin] += 1
                            return item, int((current_date - candidate_date).days)
                        candidate_records.append((candidate_date, eligible_items))
                        if len(candidate_records) >= self.repeat_structure_candidate_dates:
                            break
                    if candidate_records:
                        eligible_union = set().union(*(
                            items for _date, items in candidate_records
                        ))
                        structural = choose_coherent_basket_neighbor(
                            rng, fit.basket_neighbors, selected_items,
                            lambda value: value in eligible_union,
                            coherence_strength=self.basket_coherence_strength,
                            candidate_multiplier=(
                                marginal_multiplier
                                if self.marginal_popularity_strength > 0 else None
                            ),
                        )
                        if structural is not None:
                            candidate_date = prior_last_date[structural]
                            interval_bin_counts[stratum][selected_bin] += 1
                            return structural, int((current_date - candidate_date).days)
                        candidate_date, eligible_items = candidate_records[0]
                        item = (
                            marginal_choice(eligible_items)
                            if self.marginal_popularity_strength > 0
                            else sorted(eligible_items)[
                                int(rng.integers(len(eligible_items)))
                            ]
                        )
                        interval_bin_counts[stratum][selected_bin] += 1
                        return item, int((current_date - candidate_date).days)
                raise RuntimeError("No repeat candidate despite non-empty prior history")

            for date, same_day_orders in user_orders.groupby("timestamp", sort=True):
                prior_items = set(prior_counts)
                day_rows = []
                for order in same_day_orders.itertuples(index=False):
                    selected: list[str] = []
                    selected_set: set[str] = set()
                    for _ in range(order.basket_size):
                        can_repeat = len(selected_set & prior_items) < len(prior_items)
                        remaining_slots = max(total_slots - assigned_slots, 1)
                        remaining_catalog = len(fit.catalog) - len(globally_scheduled)
                        coverage_is_mandatory = (
                            self.strategy == "structure_aware"
                            and remaining_catalog >= remaining_slots
                        )
                        do_repeat = (
                            can_repeat
                            and not coverage_is_mandatory
                            and rng.random() < order.repeat_probability
                        )
                        if do_repeat:
                            item = ""
                            if self.strategy in {"behavior_aware", "structure_aware"}:
                                user_stratum = activity_stratum(int(len(user_orders)))
                                item, _actual_gap = calibrated_gap_item(
                                    date, user_stratum, selected_set
                                )
                            else:
                                for _attempt in range(32):
                                    candidate = prior_occurrences[
                                        int(rng.integers(len(prior_occurrences)))
                                    ]
                                    if candidate not in selected_set:
                                        item = candidate
                                        break
                            if not item:
                                item = next(candidate for candidate in prior_list if candidate not in selected_set)
                        else:
                            item = draw_explore(selected_set)
                        selected.append(item)
                        selected_set.add(item)
                        generated_item_counts[item] += 1
                        globally_scheduled.add(item)
                        assigned_slots += 1
                    for item in selected:
                        day_rows.append((order, item))
                for order, item in day_rows:
                    event_rows.append({
                        "user_id": user_id, "item_id": item, "timestamp": date,
                        "event_id": stable_id("event", self.seed, event_number),
                        "basket_id": order.order_id, "order_id": order.order_id,
                        "rating": pd.NA, "domain": "b2b_synthetic",
                    })
                    event_number += 1
                    if item not in prior_counts:
                        prior_list.append(item)
                        remove_unseen(item)
                    prior_counts[item] = prior_counts.get(item, 0) + 1
                    prior_occurrences.append(item)
                    update_last_date(item, date)
                    globally_seen.add(item)
        events = pd.DataFrame(event_rows)
        # Item tokens are arbitrary in the generated process. A deterministic
        # one-to-one rank alignment maps them back to the retained real catalog
        # without changing any sequence, basket, or repeat relation.
        generated_popularity = events.item_id.value_counts()
        generated_rank = sorted(
            generated_popularity.index,
            key=lambda item: (-int(generated_popularity[item]), str(item)),
        )
        if self.strategy != "structure_aware":
            popularity_mapping = dict(zip(generated_rank, fit.catalog.astype(str)))
            events["item_id"] = events.item_id.map(popularity_mapping)
        generated_catalog_size = int(events.item_id.nunique())
        if generated_catalog_size != len(fit.catalog):
            raise RuntimeError(
                "Catalog coverage invariant failed: "
                f"generated {generated_catalog_size} of {len(fit.catalog)} items"
            )
        events["rating"] = events.rating.astype("Float64")
        metadata = {
            "generator": f"b2b_{self.strategy}", "seed": self.seed,
            "fit_window": {"start": str(fit.train_start), "end": str(fit.train_end)},
            "fitted_on": {"users": len(fit.order_counts), "orders": int(fit.order_counts.sum()),
                          "items": len(fit.catalog)},
            "target_aggregate_repeat_rate": fit.target_repeat_rate,
            "repeat_probability_calibration": calibration,
            "repeat_prior_strength": self.repeat_prior_strength,
            "short_history_pooling": {
                "enabled": self.short_history_pooling_strength > 0,
                "strength": self.short_history_pooling_strength,
                "max_orders": self.short_history_max_orders,
                "formula": "weight=n_orders/(n_orders+strength)",
                "features": [
                    "smoothed_repeat_rate", "recency_days", "history_span_days"
                ],
            },
            "repeat_interval_calibration": (
                "feasible_calendar_bins_by_activity_stratum"
                if self.strategy in {"behavior_aware", "structure_aware"}
                else None
            ),
            "repeat_maturity_normalization": (
                "eligible-slot-weighted_within_user"
                if self.strategy in {"behavior_aware", "structure_aware"}
                else None
            ),
            "repeat_interval_bin_edges_days": fit.repeat_gap_bin_edges.tolist(),
            "new_synthetic_user_ids": True, "real_catalog_ids_retained": True,
            "catalog_mapping": (
                "identity_for_structure_aware"
                if self.strategy == "structure_aware"
                else "one_to_one_popularity_rank_alignment"
            ),
            "cooccurrence_strength": (
                self.cooccurrence_strength if self.strategy == "structure_aware" else None
            ),
            "basket_coherence_strength": (
                self.basket_coherence_strength if self.strategy == "structure_aware" else None
            ),
            "repeat_structure_candidate_dates": (
                self.repeat_structure_candidate_dates
                if self.strategy == "structure_aware" else None
            ),
            "basket_neighbor_top_k": 50 if self.strategy == "structure_aware" else None,
            "basket_neighbor_min_user_support": (
                self.basket_neighbor_min_user_support
                if self.strategy == "structure_aware" else None
            ),
            "marginal_popularity_calibration": {
                "enabled": self.marginal_popularity_strength > 0,
                "strength": self.marginal_popularity_strength,
                "formula": "((target_count + 1) / (generated_count + 1)) ** strength",
                "target": "real training order-item marginal frequency",
            },
        }
        return GeneratorRun(events=events, metadata=metadata)

