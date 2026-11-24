from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ImplicitInteractions:
    user_ids: tuple[str, ...]
    item_ids: tuple[str, ...]
    user_index: dict[str, int]
    item_index: dict[str, int]
    positive_users: np.ndarray
    positive_items: np.ndarray
    positives_by_user: tuple[frozenset[int], ...]


@dataclass
class BPRModel:
    user_factors: np.ndarray
    item_factors: np.ndarray
    item_bias: np.ndarray
    user_ids: tuple[str, ...]
    item_ids: tuple[str, ...]
    item_index: dict[str, int]
    embedding_size: int
    model_seed: int


@dataclass(frozen=True)
class FoldInDiagnostics:
    converged: bool
    iterations: int
    initial_loss: float
    final_loss: float
    final_gradient_norm: float
    backtracking_reductions: int
    positive_items: int
    training_pairs: int


def prepare_implicit_interactions(
    events: pd.DataFrame, catalog: Iterable[str]
) -> ImplicitInteractions:
    required = {"user_id", "item_id"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Implicit interactions missing columns: {sorted(missing)}")
    if events[["user_id", "item_id"]].isna().any().any():
        raise ValueError("Implicit interactions contain null identifiers")
    item_ids = tuple(sorted({str(item) for item in catalog}))
    if not item_ids:
        raise ValueError("Catalog cannot be empty")
    item_index = {item: index for index, item in enumerate(item_ids)}
    pairs = events[["user_id", "item_id"]].astype(str).drop_duplicates()
    unknown = set(pairs.item_id) - set(item_ids)
    if unknown:
        raise ValueError(f"Training events contain out-of-catalog items: {sorted(unknown)[:5]}")
    user_ids = tuple(sorted(pairs.user_id.unique()))
    if not user_ids:
        raise ValueError("Training interactions cannot be empty")
    user_index = {user: index for index, user in enumerate(user_ids)}
    pairs = pairs.sort_values(["user_id", "item_id"], kind="stable")
    positive_users = pairs.user_id.map(user_index).to_numpy(dtype=np.int64)
    positive_items = pairs.item_id.map(item_index).to_numpy(dtype=np.int64)
    by_user: list[set[int]] = [set() for _ in user_ids]
    for user, item in zip(positive_users, positive_items):
        by_user[int(user)].add(int(item))
    if any(len(values) == len(item_ids) for values in by_user):
        raise ValueError("A training user interacted with the entire catalog; no negative exists")
    return ImplicitInteractions(
        user_ids=user_ids, item_ids=item_ids, user_index=user_index,
        item_index=item_index, positive_users=positive_users,
        positive_items=positive_items,
        positives_by_user=tuple(frozenset(values) for values in by_user),
    )


def _sample_negatives(
    rng: np.random.Generator, users: np.ndarray,
    positives_by_user: tuple[frozenset[int], ...], item_count: int,
) -> np.ndarray:
    negatives = rng.integers(0, item_count, size=len(users), dtype=np.int64)
    invalid = np.fromiter(
        (int(item) in positives_by_user[int(user)] for user, item in zip(users, negatives)),
        dtype=bool, count=len(users),
    )
    attempts = 0
    while invalid.any():
        negatives[invalid] = rng.integers(0, item_count, size=int(invalid.sum()))
        invalid = np.fromiter(
            (int(item) in positives_by_user[int(user)] for user, item in zip(users, negatives)),
            dtype=bool, count=len(users),
        )
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("Negative sampling did not converge")
    return negatives


def train_bpr(
    interactions: ImplicitInteractions,
    embedding_size: int,
    learning_rate: float,
    regularization: float,
    epochs: int,
    model_seed: int,
    batch_size: int = 2048,
) -> tuple[BPRModel, pd.DataFrame]:
    if embedding_size <= 0 or epochs <= 0 or batch_size <= 0:
        raise ValueError("embedding_size, epochs and batch_size must be positive")
    if learning_rate <= 0 or regularization < 0:
        raise ValueError("learning_rate must be positive and regularization non-negative")
    rng = np.random.default_rng(model_seed)
    scale = 0.1 / np.sqrt(embedding_size)
    users = rng.normal(0, scale, (len(interactions.user_ids), embedding_size))
    items = rng.normal(0, scale, (len(interactions.item_ids), embedding_size))
    bias = np.zeros(len(interactions.item_ids), dtype=float)
    order = np.arange(len(interactions.positive_users))
    history = []
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        epoch_log_likelihood = 0.0
        correct = 0
        observations = 0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            u = interactions.positive_users[indices]
            i = interactions.positive_items[indices]
            j = _sample_negatives(
                rng, u, interactions.positives_by_user, len(interactions.item_ids)
            )
            user_values = users[u].copy()
            positive_values = items[i].copy()
            negative_values = items[j].copy()
            margin = (
                bias[i] - bias[j]
                + np.einsum("ij,ij->i", user_values, positive_values - negative_values)
            )
            margin = np.clip(margin, -35.0, 35.0)
            gradient = 1.0 / (1.0 + np.exp(margin))
            user_gradient = (
                gradient[:, None] * (positive_values - negative_values)
                - regularization * user_values
            )
            positive_gradient = (
                gradient[:, None] * user_values - regularization * positive_values
            )
            negative_gradient = (
                -gradient[:, None] * user_values - regularization * negative_values
            )
            np.add.at(users, u, learning_rate * user_gradient)
            np.add.at(items, i, learning_rate * positive_gradient)
            np.add.at(items, j, learning_rate * negative_gradient)
            np.add.at(bias, i, learning_rate * (gradient - regularization * bias[i]))
            np.add.at(bias, j, learning_rate * (-gradient - regularization * bias[j]))
            epoch_log_likelihood += float(np.logaddexp(0.0, -margin).sum())
            correct += int((margin > 0).sum())
            observations += len(margin)
        finite = np.isfinite(users).all() and np.isfinite(items).all() and np.isfinite(bias).all()
        if not finite:
            raise FloatingPointError(f"BPR diverged at epoch {epoch}")
        history.append({
            "epoch": epoch,
            "mean_pairwise_log_loss": epoch_log_likelihood / observations,
            "sampled_pairwise_accuracy": correct / observations,
            "user_factor_l2_mean": float(np.linalg.norm(users, axis=1).mean()),
            "item_factor_l2_mean": float(np.linalg.norm(items, axis=1).mean()),
        })
    return BPRModel(
        user_factors=users, item_factors=items, item_bias=bias,
        user_ids=interactions.user_ids, item_ids=interactions.item_ids,
        item_index=interactions.item_index, embedding_size=embedding_size,
        model_seed=int(model_seed),
    ), pd.DataFrame(history)


def stable_query_seed(query_id: str, model_seed: int) -> int:
    digest = hashlib.sha256(f"{query_id}|{model_seed}|fold-in".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def fold_in_user(
    model: BPRModel,
    history_items: Iterable[str],
    steps: int,
    learning_rate: float,
    regularization: float,
    seed: int,
) -> np.ndarray:
    if steps <= 0 or learning_rate <= 0 or regularization < 0:
        raise ValueError("Invalid fold-in hyperparameters")
    positives = sorted({model.item_index[str(item)] for item in history_items
                        if str(item) in model.item_index})
    if not positives:
        raise ValueError("Fold-in requires at least one in-catalog history item")
    if len(positives) == len(model.item_ids):
        raise ValueError("Fold-in history covers the entire catalog")
    positive_set = frozenset(positives)
    rng = np.random.default_rng(seed)
    vector = np.zeros(model.embedding_size, dtype=float)
    for _ in range(steps):
        order = rng.permutation(positives)
        negatives = rng.integers(0, len(model.item_ids), size=len(order))
        invalid = np.asarray([int(value) in positive_set for value in negatives])
        while invalid.any():
            negatives[invalid] = rng.integers(0, len(model.item_ids), size=int(invalid.sum()))
            invalid = np.asarray([int(value) in positive_set for value in negatives])
        positive_values = model.item_factors[order]
        negative_values = model.item_factors[negatives]
        margins = (
            model.item_bias[order] - model.item_bias[negatives]
            + (positive_values - negative_values) @ vector
        )
        gradients = 1.0 / (1.0 + np.exp(np.clip(margins, -35.0, 35.0)))
        update = (
            (gradients[:, None] * (positive_values - negative_values)).mean(axis=0)
            - regularization * vector
        )
        vector += learning_rate * update
        if not np.isfinite(vector).all():
            raise FloatingPointError("Fold-in diverged")
    return vector


def fold_in_user_to_convergence(
    model: BPRModel,
    history_items: Iterable[str],
    regularization: float,
    seed: int,
    max_iterations: int = 500,
    min_iterations: int = 10,
    tolerance: float = 1e-6,
    patience: int = 5,
    negatives_per_positive: int = 5,
    initial_step_size: float = 1.0,
) -> tuple[np.ndarray, FoldInDiagnostics]:
    """Convex full-batch fold-in with fixed negatives and backtracking.

    Item factors and biases remain frozen. Fixed query-specific negatives make
    the objective deterministic; Armijo backtracking removes the need to tune
    an arbitrary number of SGD steps or learning rate on validation targets.
    """
    if regularization <= 0:
        raise ValueError("Fold-in regularization must be positive")
    if max_iterations <= 0 or min_iterations <= 0 or min_iterations > max_iterations:
        raise ValueError("Invalid fold-in iteration limits")
    if tolerance <= 0 or patience <= 0 or negatives_per_positive <= 0:
        raise ValueError("Invalid fold-in convergence parameters")
    if initial_step_size <= 0:
        raise ValueError("initial_step_size must be positive")
    positives = np.asarray(sorted({
        model.item_index[str(item)] for item in history_items
        if str(item) in model.item_index
    }), dtype=np.int64)
    if len(positives) == 0:
        raise ValueError("Fold-in requires at least one in-catalog history item")
    if len(positives) == len(model.item_ids):
        raise ValueError("Fold-in history covers the entire catalog")
    positive_set = frozenset(map(int, positives))
    rng = np.random.default_rng(seed)
    repeated_positive = np.repeat(positives, negatives_per_positive)
    negatives = rng.integers(0, len(model.item_ids), size=len(repeated_positive))
    invalid = np.asarray([int(value) in positive_set for value in negatives])
    while invalid.any():
        negatives[invalid] = rng.integers(
            0, len(model.item_ids), size=int(invalid.sum())
        )
        invalid = np.asarray([int(value) in positive_set for value in negatives])
    differences = (
        model.item_factors[repeated_positive] - model.item_factors[negatives]
    )
    bias_difference = model.item_bias[repeated_positive] - model.item_bias[negatives]

    def objective_gradient(vector: np.ndarray) -> tuple[float, np.ndarray]:
        margins = np.clip(bias_difference + differences @ vector, -35.0, 35.0)
        pair_loss = np.logaddexp(0.0, -margins)
        sigmoid_negative = 1.0 / (1.0 + np.exp(margins))
        loss = float(pair_loss.mean() + 0.5 * regularization * np.dot(vector, vector))
        gradient = (
            -(sigmoid_negative[:, None] * differences).mean(axis=0)
            + regularization * vector
        )
        return loss, gradient

    vector = np.zeros(model.embedding_size, dtype=float)
    loss, gradient = objective_gradient(vector)
    initial_loss = loss
    stable_iterations = 0
    reductions = 0
    converged = False
    final_iteration = 0
    armijo = 1e-4
    for iteration in range(1, max_iterations + 1):
        gradient_norm_sq = float(np.dot(gradient, gradient))
        gradient_norm = float(np.sqrt(gradient_norm_sq))
        if iteration >= min_iterations and gradient_norm <= tolerance:
            converged = True
            final_iteration = iteration - 1
            break
        step_size = initial_step_size
        accepted = False
        while step_size >= 1e-12:
            candidate = vector - step_size * gradient
            candidate_loss, candidate_gradient = objective_gradient(candidate)
            if candidate_loss <= loss - armijo * step_size * gradient_norm_sq:
                accepted = True
                break
            step_size *= 0.5
            reductions += 1
        if not accepted:
            raise FloatingPointError("Fold-in backtracking failed to find a descent step")
        relative_change = abs(loss - candidate_loss) / max(1.0, abs(loss))
        vector, loss, gradient = candidate, candidate_loss, candidate_gradient
        final_iteration = iteration
        if iteration >= min_iterations and relative_change <= tolerance:
            stable_iterations += 1
        else:
            stable_iterations = 0
        if stable_iterations >= patience:
            converged = True
            break
        if not np.isfinite(vector).all() or not np.isfinite(loss):
            raise FloatingPointError("Fold-in convergence optimization diverged")
    final_gradient_norm = float(np.linalg.norm(gradient))
    diagnostics = FoldInDiagnostics(
        converged=converged, iterations=int(final_iteration),
        initial_loss=float(initial_loss), final_loss=float(loss),
        final_gradient_norm=final_gradient_norm,
        backtracking_reductions=int(reductions),
        positive_items=len(positives), training_pairs=len(repeated_positive),
    )
    return vector, diagnostics


def bpr_full_ranking(
    model: BPRModel, user_vector: np.ndarray,
    excluded_items: Iterable[str] = (),
) -> list[str]:
    if user_vector.shape != (model.embedding_size,) or not np.isfinite(user_vector).all():
        raise ValueError("Invalid fold-in user vector")
    excluded = {str(item) for item in excluded_items}
    if not excluded <= set(model.item_ids):
        raise ValueError("Excluded items must belong to the model catalog")
    scores = model.item_bias + model.item_factors @ user_vector
    if not np.isfinite(scores).all():
        raise FloatingPointError("BPR produced non-finite ranking scores")
    return sorted(
        model.item_ids,
        key=lambda item: (
            1 if item in excluded else 0,
            -float(scores[model.item_index[item]]), item,
        ),
    )
