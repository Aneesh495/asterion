"""Bounded binary64 standardization of finite acquisition descriptor columns."""

import numpy as np

from asterion.contracts.errors import ContractError


def standardize_descriptors(descriptors):
    values = np.asarray(descriptors, dtype=np.float64)
    if (
        values.ndim != 2
        or not values.shape[0]
        or not values.shape[1]
        or not np.isfinite(values).all()
    ):
        raise ContractError("standardization requires a nonempty finite descriptor matrix")
    # A power of two is exact for nearby representable normal values.
    # Subtract an anchor before averaging: averaging unit values near one
    # would round away the small residual shared by adjacent large floats.
    _, exponent = np.frexp(np.max(np.abs(values), axis=0))
    with np.errstate(over="ignore", under="ignore"):
        unit = np.ldexp(values, -exponent)
        delta = unit - unit[0]
        centered = delta - delta.mean(0)
        deviation = np.sqrt(np.mean(centered * centered, axis=0))
        floor = np.ldexp(1e-6, -exponent)
        use_deviation = deviation > floor
        normalized = np.empty_like(centered)
        normalized[:, use_deviation] = centered[:, use_deviation] / deviation[use_deviation]
        # Rescale after dividing by the physical floor: an intermediate
        # floor in unit coordinates can overflow for subnormal columns.
        normalized[:, ~use_deviation] = np.ldexp(
            centered[:, ~use_deviation] / 1e-6, exponent[~use_deviation]
        )
    if not np.isfinite(normalized).all():
        raise ContractError("standardized descriptor coordinates are not finite")
    return normalized
