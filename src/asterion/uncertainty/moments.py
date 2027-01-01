"""Scaled committee moments avoid overflow before validity policy can inspect a result."""

from fractions import Fraction

import numpy as np

from asterion.contracts.errors import ContractError


def scaled_moments(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 2 or values.shape[0] != 3 or not np.isfinite(values).all():
        raise ContractError("committee moments require three finite member observations")
    scale = np.max(np.abs(values), axis=0)
    denominator = np.where(scale > 0, scale, 1)
    normalized = values / denominator
    mean_normalized = normalized.sum(axis=0) / 3

    # A shared scale can erase a small member before cancellation of two
    # opposite large members. For mixed signs, add sorted extremes first and
    # retain both rounding residuals (TwoSum). Fall back to the bounded
    # normalized sum when the raw sum is outside the representable range.
    def two_sum(a, b):
        total = a + b
        part = total - a
        residual = (a - (total - part)) + (b - part)
        return total, residual

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        low, middle, high = np.sort(values, axis=0)
        pair, error_pair = two_sum(low, high)
        total, error_total = two_sum(pair, middle)
        corrected_mean = (total + (error_pair + error_total)) / 3
        use_corrected = (low < 0) & (high > 0) & np.isfinite(corrected_mean)

        # For n=3 the sample variance equals the sum of squared pairwise
        # differences divided by six. Subtract original finite values first
        # to retain adjacent-float gaps. Only a difference that would
        # overflow is formed using normalized terms instead.
        differences = []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            raw = values[i] - values[j]
            differences.append(
                np.where(np.isfinite(raw), raw / denominator, normalized[i] - normalized[j])
            )
        deviation = np.sqrt(sum(delta * delta for delta in differences) / 6)
    try:
        with np.errstate(over="raise", invalid="raise"):
            mean = np.where(use_corrected, corrected_mean, mean_normalized * scale)
            deviation = deviation * scale
    except FloatingPointError as error:
        raise ContractError("committee moment exceeds finite physical output range") from error
    if not np.isfinite(mean).all() or not np.isfinite(deviation).all():
        raise ContractError("nonfinite aggregated committee moment")
    return mean, deviation


def member_statistics(energies, forces, atom_counts):
    energies, forces = np.asarray(energies), np.asarray(forces)
    counts = np.asarray(atom_counts)
    if (
        counts.ndim != 1
        or not len(counts)
        or counts.dtype.kind not in "iu"
        or np.any(counts <= 0)
        or energies.shape != (3, len(counts))
        or forces.shape != (3, int(counts.sum()), 3)
    ):
        raise ContractError("committee member, geometry and Cartesian axes disagree")
    energy_mean, energy_std = scaled_moments(energies)
    force_mean, force_std = scaled_moments(forces)
    pointers = np.r_[0, counts.cumsum()]
    scores = []
    for begin, end in zip(pointers[:-1], pointers[1:]):
        block = force_std[begin:end]
        scale = float(np.max(block))
        scores.append(scale * float(np.sqrt(np.mean((block / scale) ** 2))) if scale else 0.0)
    score_array = np.asarray(scores)
    if not np.isfinite(score_array).all():
        raise ContractError("nonfinite aggregated force-disagreement score")
    return energy_mean, force_mean, energy_std, force_std, score_array


def conformal_parameters(scores, errors, alpha):
    scores = np.asarray(scores, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    if not np.isfinite(scores).all() or not np.isfinite(errors).all():
        raise ContractError("calibration values exceed finite physical output range")
    ordered = np.sort(scores)
    center = float(ordered[(len(ordered) - 1) // 2] / 2 + ordered[len(ordered) // 2] / 2)
    floor = max(center * 0.01, 1e-8)
    scales = np.maximum(scores, floor)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            ratios = errors / scales
    except FloatingPointError as error:
        raise ContractError("calibration ratio exceeds finite physical output range") from error
    # Split-conformal coverage of 1 - alpha needs the ceil((n + 1)(1 - alpha))-th ratio. When that
    # rank exceeds n, no finite multiplier carries the guarantee, so refuse rather than fall back
    # to the largest ratio (which only guarantees n / (n + 1) coverage).
    # A binary float immediately below a finite-sample boundary can round
    # (n+1)*(1-alpha) down to the boundary integer. Use its exact ratio,
    # preserving the requested coverage rather than silently dropping a rank.
    try:
        numerator, denominator = alpha.as_integer_ratio()
    except (AttributeError, OverflowError, ValueError) as error:
        raise ContractError("coverage target must be a finite real number") from error
    if not 0 < numerator < denominator:
        raise ContractError("coverage target must lie strictly between zero and one")
    complement = denominator - numerator
    rank = ((len(ratios) + 1) * complement + denominator - 1) // denominator
    if rank > len(ratios):
        raise ContractError(
            f"{len(ratios)} calibration geometries cannot certify {1 - alpha:.0%} coverage; "
            f"at least {(complement + numerator - 1) // numerator} are required"
        )
    multiplier = float(np.sort(ratios)[rank - 1])
    # Round-to-nearest division is monotone, but the selected bin may lie
    # below its exact order statistic (including a positive ratio at zero).
    # Values in strictly smaller bins are already below the threshold;
    # only tied bins need exact integer-rational comparison.
    covered = int(np.count_nonzero(ratios < multiplier))
    threshold = Fraction(multiplier)
    for index in np.flatnonzero(ratios == multiplier):
        if Fraction(float(errors[index])) <= threshold * Fraction(float(scales[index])):
            covered += 1
    if covered < rank:
        if multiplier == np.finfo(np.float64).max:
            raise ContractError("calibration ratio exceeds finite physical output range")
        multiplier = float(np.nextafter(multiplier, np.inf))
    return multiplier, floor
