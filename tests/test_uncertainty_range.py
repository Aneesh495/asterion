from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

from asterion.contracts.errors import ContractError
from asterion.uncertainty.committee import Calibration
from asterion.uncertainty.moments import (
    conformal_parameters,
    member_statistics,
    scaled_moments,
)


def calibration(multiplier=1, floor=1e-8):
    return Calibration(
        multiplier,
        floor,
        0.1,
        10,
        ("member1", "member2", "member3"),
        tuple(f"geometry:{i}" for i in range(10)),
    )


def test_committee_mean_of_large_equal_members_does_not_overflow():
    mean, deviation = scaled_moments(np.full((3, 1), 1.7e308))
    assert mean[0] == 1.7e308 and deviation[0] == 0


def test_large_finite_member_disagreement_avoids_squared_overflow():
    mean, deviation = scaled_moments(np.array([[1e200], [0.0], [-1e200]]))
    assert mean[0] == 0 and deviation[0] == 1e200


def test_force_score_uses_scaled_rms_over_cartesian_components():
    forces = np.zeros((3, 1, 3))
    forces[:, 0, 0] = [1e200, 0, -1e200]
    *_, score = member_statistics(np.zeros((3, 1)), forces, [1])
    np.testing.assert_allclose(score, [1e200 / np.sqrt(3)], rtol=1e-15)


def test_float32_outputs_are_aggregated_without_float32_variance_overflow():
    values = np.array([[1e30], [0.0], [-1e30]], dtype=np.float32)
    mean, deviation = scaled_moments(values)
    assert mean[0] == 0 and np.isfinite(deviation).all()
    assert deviation[0] == float(values[0, 0])


def test_committee_rejects_unrepresentable_sample_deviation():
    with pytest.raises(ContractError, match="finite physical output range"):
        scaled_moments(np.array([[1.7e308], [-1.7e308], [1.7e308]]))


def test_member_statistics_rejects_atom_partitions_that_hide_force_components():
    with pytest.raises(ContractError, match="axes"):
        member_statistics(np.zeros((3, 2)), np.zeros((3, 4, 3)), [1, 2])


def test_member_statistics_matches_independent_ordinary_numpy_moments():
    rng = np.random.default_rng(491)
    energy, force = rng.normal(size=(3, 2)), rng.normal(size=(3, 5, 3))
    energy_mean, force_mean, energy_std, force_std, scores = member_statistics(
        energy, force, [2, 3]
    )
    np.testing.assert_allclose(energy_mean, energy.mean(0), atol=1e-15)
    np.testing.assert_allclose(force_mean, force.mean(0), atol=1e-15)
    np.testing.assert_allclose(energy_std, energy.std(0, ddof=1), atol=1e-15)
    np.testing.assert_allclose(force_std, force.std(0, ddof=1), atol=1e-15)
    np.testing.assert_allclose(
        scores,
        [np.sqrt(np.mean(force.std(0, ddof=1)[a:b] ** 2)) for a, b in ((0, 2), (2, 5))],
        atol=1e-15,
    )


def test_calibration_rejects_overflow_in_final_bound():
    with pytest.raises(ContractError, match="bound exceeds"):
        calibration(multiplier=2).bounds(np.array([1e308]))


def test_calibration_rejects_unrepresentable_error_to_disagreement_ratio():
    with pytest.raises(ContractError, match="ratio exceeds"):
        Calibration.fit(
            np.zeros(10),
            np.full(10, 1e308),
            0.1,
            ("member1", "member2", "member3"),
            [f"g:{i}" for i in range(10)],
        )


def test_calibration_median_of_large_scores_remains_finite():
    result = Calibration.fit(
        np.full(10, 1.7e308),
        np.full(10, 1e100),
        0.1,
        ("member1", "member2", "member3"),
        [f"g:{i}" for i in range(10)],
    )
    assert np.isfinite(result.floor) and result.floor == 1.7e306
    np.testing.assert_allclose(result.bounds(np.full(10, 1.7e308)), np.full(10, 1e100), rtol=1e-15)


def test_zero_error_bound_stays_available_at_large_finite_disagreement():
    np.testing.assert_array_equal(calibration(multiplier=0).bounds(np.array([1.7e308])), [0])


def test_conformal_rank_uses_finite_sample_quantile():
    scores = np.ones(19)
    errors = np.arange(1.0, 20.0)
    # ceil((19 + 1) * 0.9) = 18, so the 18th smallest ratio is the multiplier.
    assert conformal_parameters(scores, errors, 0.1)[0] == 18.0
    assert conformal_parameters(scores, errors, 0.05)[0] == 19.0


def test_conformal_refuses_coverage_the_calibration_set_cannot_certify():
    # With 10 geometries the largest ratio only certifies 10/11 coverage, not 95 percent.
    with pytest.raises(ContractError, match="at least 19 are required"):
        conformal_parameters(np.ones(10), np.arange(1.0, 11.0), 0.05)


def test_calibration_fit_rejects_undersized_set_for_tight_alpha():
    with pytest.raises(ContractError, match="cannot certify"):
        Calibration.fit(
            np.ones(10),
            np.arange(1.0, 11.0),
            0.05,
            ("member1", "member2", "member3"),
            tuple(f"geometry:{i}" for i in range(10)),
        )


def test_mixed_exponent_committee_mean_is_permutation_invariant():
    # The residual is far below the dominant exponent, but the two dominant
    # terms cancel exactly. The real mean is the residual divided by three.
    for residual in (1.0, 1e-100, 1e-300):
        for members in permutations((1e308, residual, -1e308)):
            mean, deviation = scaled_moments(np.array(members)[:, None])
            assert mean[0] == pytest.approx(residual / 3, rel=2e-15, abs=0)
            assert deviation[0] == pytest.approx(1e308, rel=2e-15)


def test_adjacent_large_members_preserve_small_representable_disagreement():
    # Subtract the exact input floats with a high-precision independent
    # oracle; a normalized mean can blur adjacent representable floats.
    for base in (1e100, 1e200, 1e300):
        upper = np.nextafter(base, np.inf)
        next_upper = np.nextafter(upper, np.inf)
        for members in permutations((base, upper, next_upper)):
            with localcontext() as ctx:
                ctx.prec = 800
                values = [Decimal.from_float(float(value)) for value in members]
                mu = sum(values) / Decimal(3)
                wanted = (sum((value - mu) ** 2 for value in values) / Decimal(2)).sqrt()
            mean, deviation = scaled_moments(np.array(members)[:, None])
            assert mean[0] == pytest.approx(float(mu), rel=2e-15, abs=0)
            assert deviation[0] == pytest.approx(float(wanted), rel=2e-15, abs=0)


def test_conformal_rank_respects_adjacent_float_coverage_targets():
    scores = np.ones(19)
    errors = np.arange(1.0, 20.0)
    below_tenth = np.nextafter(0.1, 0.0)
    below_twentieth = np.nextafter(0.05, 0.0)
    assert conformal_parameters(scores, errors, 0.1)[0] == 18.0
    assert conformal_parameters(scores, errors, below_tenth)[0] == 19.0
    assert conformal_parameters(scores, errors, 0.05)[0] == 19.0
    with pytest.raises(ContractError, match="cannot certify"):
        conformal_parameters(scores, errors, below_twentieth)


def test_calibration_fit_refuses_unattainable_adjacent_float_coverage():
    with pytest.raises(ContractError, match="cannot certify"):
        Calibration.fit(
            np.ones(19),
            np.arange(1.0, 20.0),
            np.nextafter(0.05, 0.0),
            ("member1", "member2", "member3"),
            [f"g:{i}" for i in range(19)],
        )


def test_calibration_positive_subnormal_ratio_cannot_authorize_zero_bound():
    scores = np.full(19, 1e308)
    errors = np.full(19, np.nextafter(0.0, 1.0))
    result = Calibration.fit(
        scores, errors, 0.1, ("member1", "member2", "member3"), tuple(map(str, range(19)))
    )
    assert result.multiplier > 0
    assert np.count_nonzero(result.bounds(scores) >= errors) == 19


def test_conformal_multiplier_is_exactly_conservative_at_rank_boundary():
    scores = np.full(19, 3.0)
    errors = np.ones(19)
    multiplier, floor = conformal_parameters(scores, errors, 0.1)
    rank = 18
    exact = sorted(
        Fraction(float(error)) / Fraction(float(max(score, floor)))
        for error, score in zip(errors, scores, strict=True)
    )[rank - 1]
    assert Fraction(multiplier) >= exact
    assert Fraction(float(np.nextafter(multiplier, 0.0))) < exact


def test_conformal_near_ties_preserve_exact_rank_without_always_rounding_up():
    scores = np.ones(19)
    errors = np.ones(19)
    scores[:16] = 3.0
    scores[16:] = [1.0, 1.0, 1.0]
    errors[16:] = [1.0, 1.0, np.nextafter(1.0, np.inf)]
    result, _ = conformal_parameters(scores, errors, 0.1)
    assert result == 1.0


def test_exact_conformal_threshold_matches_independent_seeded_rational_oracle():
    rng = np.random.default_rng(721)
    score_values = np.ldexp(np.ones(5), [-20, 0, 300, 600, 900])
    error_values = np.ldexp(np.ones(5), [-1074, -500, 0, 100, 700])
    for _ in range(64):
        scores = rng.choice(score_values, size=19)
        errors = rng.choice(error_values, size=19)
        multiplier, floor = conformal_parameters(scores, errors, 0.1)
        exact = sorted(
            Fraction(float(error)) / Fraction(float(max(score, floor)))
            for error, score in zip(errors, scores, strict=True)
        )[17]
        assert Fraction(multiplier) >= exact
        if multiplier:
            assert Fraction(float(np.nextafter(multiplier, 0.0))) < exact


def test_calibration_float32_input_does_not_downcast_bound_arithmetic():
    scores = np.full(19, 3.0, dtype=np.float32)
    errors = np.ones(19, dtype=np.float32)
    result = Calibration.fit(
        scores, errors, 0.1, ("member1", "member2", "member3"), tuple(map(str, range(19)))
    )
    assert result.multiplier == np.nextafter(1.0 / 3.0, np.inf)
    bounds = result.bounds(scores)
    assert bounds.dtype == np.float64
    assert np.all(bounds >= errors)
