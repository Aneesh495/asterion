from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from asterion.acquisition.descriptor_scale import standardize_descriptors
from asterion.contracts.errors import ContractError


@dataclass
class Choices:
    rows: list[int]
    scores: list[float]
    novelty: list[float]
    policy: str
    seed: int


def rank01(values):
    # Equal evidence receives equal rank; array order is not a model feature.
    return (rankdata(values, method="average") - 1) / max(len(values) - 1, 1)


def rank_novelty(values):
    """Treat differences within binary64 roundoff as equal geometry evidence."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    begin = 0
    while begin < len(order):
        end = begin + 1
        anchor = values[order[begin]]
        while end < len(order):
            current = values[order[end]]
            bound = 16 * np.finfo(float).eps * max(abs(anchor), abs(current))
            if current - anchor > bound:
                break
            end += 1
        ranks[order[begin:end]] = (begin + end - 1) / (2 * max(len(values) - 1, 1))
        begin = end
    return ranks


def choose(pool_rows, descriptor, revealed, count, policy, seed, uncertainty=None, weight=0.5):
    pool_rows = np.asarray(pool_rows, dtype=np.int64)
    descriptor = np.asarray(descriptor, dtype=np.float64)
    if descriptor.shape[0] != len(pool_rows) or len(set(pool_rows.tolist())) != len(pool_rows):
        raise ContractError("acquisition descriptor rows mismatch")
    if not set(revealed) <= set(pool_rows) or count < 1 or count > len(pool_rows) - len(revealed):
        raise ContractError("acquisition budget exceeds remaining unique pool")
    if not np.isfinite(descriptor).all():
        raise ContractError("nonfinite acquisition descriptors")
    # Canonical row identity is the deterministic tie-break, including a fixed seed.
    order = np.argsort(pool_rows, kind="stable")
    pool_rows, descriptor = pool_rows[order], descriptor[order]
    available = ~np.isin(pool_rows, revealed)
    indices = np.flatnonzero(available)
    if policy == "uniform":
        selected = np.random.default_rng(seed).choice(indices, count, replace=False)
        return Choices(pool_rows[selected].tolist(), [0.0] * count, [0.0] * count, policy, seed)
    if policy not in {"diversity", "uncertainty-diversity"}:
        raise ContractError("unknown acquisition policy")
    if policy == "uncertainty-diversity":
        if uncertainty is None or np.asarray(uncertainty).shape != (len(pool_rows),):
            raise ContractError("committee scores required for every allowed candidate")
        if not np.isfinite(uncertainty).all() or np.any(np.asarray(uncertainty) < 0):
            raise ContractError("invalid uncertainty acquisition scores")
        ranks = rank01(np.asarray(uncertainty)[order])
    else:
        ranks = np.zeros(len(pool_rows))
    # Coordinate-only normalization is shared with the reported diversity.
    normalized = standardize_descriptors(descriptor)
    selected_indices = np.flatnonzero(~available)
    distance = np.full(len(pool_rows), np.inf)
    if len(selected_indices):
        for index in selected_indices:
            distance = np.minimum(
                distance, np.hypot.reduce(normalized - normalized[index], axis=-1)
            )
    else:
        distance = np.hypot.reduce(normalized - normalized.mean(0), axis=-1)
    choices, recorded_scores, recorded_novelty = [], [], []
    for _ in range(count):
        novelty_rank = rank_novelty(distance)
        score = (
            novelty_rank if policy == "diversity" else weight * ranks + (1 - weight) * novelty_rank
        )
        score[~available] = -np.inf
        index = int(np.argmax(score))
        choices.append(int(pool_rows[index]))
        recorded_scores.append(float(score[index]))
        recorded_novelty.append(float(distance[index]))
        available[index] = False
        distance = np.minimum(distance, np.hypot.reduce(normalized - normalized[index], axis=-1))
    return Choices(choices, recorded_scores, recorded_novelty, policy, seed)
