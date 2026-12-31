import numpy as np
from scipy.stats import spearmanr

from asterion.contracts.errors import ContractError


def _scaled_absolute_mean(error, *, rms=False):
    """Evaluate a nonnegative average without squaring or summing its physical scale."""
    magnitude = np.abs(error)
    scale = magnitude.max()
    if scale == 0:
        return 0.0
    with np.errstate(under="ignore"):
        unit = magnitude / scale
        average = np.sqrt(np.mean(unit**2)) if rms else unit.mean()
    return float(scale * average)


def prediction_metrics(energy, force, target_energy, target_force, pointers):
    energy, force = np.asarray(energy), np.asarray(force)
    target_energy, target_force = np.asarray(target_energy), np.asarray(target_force)
    if (
        energy.ndim != 1
        or force.ndim != 2
        or force.shape[1] != 3
        or energy.shape != target_energy.shape
        or force.shape != target_force.shape
    ):
        raise ContractError("metric axes mismatch")
    if not all(np.isfinite(x).all() for x in (energy, force, target_energy, target_force)):
        raise ContractError("nonfinite prediction metrics")
    pointers = np.asarray(pointers)
    if (
        pointers.ndim != 1
        or pointers.dtype.kind not in "iu"
        or len(pointers) != len(energy) + 1
        or len(pointers) < 2
        or pointers[0] != 0
        or pointers[-1] != len(force)
        or np.any(pointers[1:] <= pointers[:-1])
    ):
        # Pointers that stop short of the atom axis would silently drop atoms from the force MAE
        # while the RMSE still counts them; empty segments would average to NaN.
        # Compare adjacent endpoints directly: unsigned differences can wrap.
        raise ContractError("metric denominators require nonempty geometry units")
    # Promote before subtraction so float32 and integer arithmetic do not truncate residuals.
    dtype = np.result_type(energy, force, target_energy, target_force, np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        energy_error = energy.astype(dtype) - target_energy.astype(dtype)
        error = force.astype(dtype) - target_force.astype(dtype)
    if not np.isfinite(energy_error).all() or not np.isfinite(error).all():
        raise ContractError("nonfinite prediction residuals")
    per_geometry = np.array(
        [_scaled_absolute_mean(error[a:b]) for a, b in zip(pointers[:-1], pointers[1:])]
    )
    return {
        "energy_mae_eV": _scaled_absolute_mean(energy_error),
        "energy_rmse_eV": _scaled_absolute_mean(energy_error, rms=True),
        "force_mae_eV_angstrom": _scaled_absolute_mean(per_geometry),
        "force_rmse_eV_angstrom": _scaled_absolute_mean(error, rms=True),
        "geometry_force_mae": per_geometry.tolist(),
        "geometries": len(energy),
        "atoms": len(force),
        "force_components": force.size,
    }


def paired_block_interval(first, second, blocks, seed=491, repetitions=2000):
    first, second, blocks = np.asarray(first), np.asarray(second), np.asarray(blocks)
    if first.shape != second.shape or first.shape != blocks.shape or not len(first):
        raise ContractError("paired block comparison requires matched nonempty units")
    if (
        first.ndim != 1
        or first.dtype.kind not in "fiu"
        or second.dtype.kind not in "fiu"
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
        or isinstance(repetitions, (bool, np.bool_))
        or not isinstance(repetitions, (int, np.integer))
        or repetitions < 1
    ):
        raise ContractError(
            "finite one-dimensional paired errors and positive integer repetitions required"
        )
    if blocks.dtype.kind in "fiu" and not np.isfinite(blocks).all():
        raise ContractError("nonfinite temporal block identities")
    unique, inverse = np.unique(blocks, return_inverse=True)
    if len(unique) < 2:
        raise ContractError("uncertainty requires >=2 independent declared blocks")

    # Integer subtraction before conversion preserves small differences near 2**64.
    if first.dtype.kind in "iu" and second.dtype.kind in "iu":
        difference = np.array([int(a) - int(b) for a, b in zip(first, second)], dtype=float)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            difference = first.astype(float) - second.astype(float)
    if not np.isfinite(difference).all():
        raise ContractError("nonfinite paired residuals")

    # A resample can contain every geometry of the largest block B times.
    # Normalize only when that accumulation could overflow; retain the ordinary
    # unscaled arithmetic and point estimate for well-scaled inputs.
    scale = float(np.max(np.abs(difference)))
    counts = np.bincount(inverse, minlength=len(unique))
    worst_count = int(counts.max()) * len(unique)
    if scale <= np.finfo(float).max / max(len(difference), worst_count):
        scale = 1.0
    totals = np.bincount(inverse, weights=difference / scale, minlength=len(unique))

    rng = np.random.default_rng(seed)
    samples = np.empty(repetitions, dtype=float)
    chunk = max(1, 1_000_000 // len(unique))
    for start in range(0, repetitions, chunk):
        stop = min(start + chunk, repetitions)
        indices = rng.integers(0, len(unique), size=(stop - start, len(unique)))
        samples[start:stop] = totals[indices].sum(1) / counts[indices].sum(1)
    quantiles = np.quantile(samples, [0.025, 0.975])
    return {
        "mean_improvement": float((difference / scale).mean() * scale),
        "lower_95": float(quantiles[0] * scale),
        "upper_95": float(quantiles[1] * scale),
        "blocks": len(unique),
        "repetitions": repetitions,
        "seed": seed,
    }


def uncertainty_metrics(scores, errors, bound):
    scores, errors, bound = map(np.asarray, (scores, errors, bound))
    if (
        scores.ndim != 1
        or not len(scores)
        or scores.shape != errors.shape
        or bound.shape != errors.shape
    ):
        raise ContractError("uncertainty arrays require matched geometry axes")
    if any(not np.isfinite(value).all() or np.any(value < 0) for value in (scores, errors, bound)):
        raise ContractError(
            "uncertainty scores, errors and bounds require finite nonnegative values"
        )
    constant = np.ptp(scores) == 0 or np.ptp(errors) == 0
    correlation = float("nan") if constant else float(spearmanr(scores, errors).statistic)
    scale = float(bound.max())
    return {
        "spearman": correlation if np.isfinite(correlation) else None,
        "coverage": float(np.mean(errors <= bound)),
        "mean_bound": float((bound / scale).mean() * scale) if scale else 0.0,
        "geometries": len(errors),
    }
