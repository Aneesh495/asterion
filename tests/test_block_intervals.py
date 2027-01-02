import numpy as np
import pytest

from asterion.contracts.errors import ContractError
from asterion.evaluation.metrics import paired_block_interval


def test_block_point_estimate_preserves_geometry_weighting():
    result = paired_block_interval([10.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0, 1, 1])
    assert result["mean_improvement"] == 4.0


def test_constant_paired_improvement_has_constant_interval():
    result = paired_block_interval([3.0, 4.0, 5.0], [1.0, 2.0, 3.0], [0, 1, 2])
    assert result["lower_95"] == result["upper_95"] == 2.0


def test_negative_learning_is_retained_as_negative_interval():
    result = paired_block_interval([1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0, 1, 2])
    assert result["mean_improvement"] == result["upper_95"] == -1.0


def test_zero_learning_is_not_positive():
    result = paired_block_interval([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0, 1, 2])
    assert result["mean_improvement"] == result["lower_95"] == 0.0


def test_block_resampling_is_reproducible():
    first = paired_block_interval([1.0, 3.0, 5.0], [0.0, 1.0, 2.0], [0, 1, 2], seed=4)
    second = paired_block_interval([1.0, 3.0, 5.0], [0.0, 1.0, 2.0], [0, 1, 2], seed=4)
    assert first == second


def test_block_resampling_is_row_permutation_invariant():
    first = paired_block_interval([1.0, 3.0, 5.0, 7.0], [0.0, 1.0, 2.0, 3.0], [0, 0, 1, 2])
    second = paired_block_interval([7.0, 3.0, 1.0, 5.0], [3.0, 1.0, 0.0, 2.0], [2, 0, 0, 1])
    assert first == second


def test_block_interval_rejects_single_correlation_unit():
    with pytest.raises(ContractError, match="independent"):
        paired_block_interval([1.0, 2.0], [0.0, 0.0], [0, 0])


def test_block_interval_rejects_empty_observations():
    with pytest.raises(ContractError, match="nonempty"):
        paired_block_interval([], [], [])


def test_block_interval_rejects_unpaired_shapes():
    with pytest.raises(ContractError, match="matched"):
        paired_block_interval([1.0, 2.0], [0.0], [0, 1])


def test_block_interval_rejects_nonfinite_error():
    with pytest.raises(ContractError, match="finite"):
        paired_block_interval([1.0, float("nan")], [0.0, 0.0], [0, 1])


def test_block_interval_rejects_nonfinite_block():
    with pytest.raises(ContractError, match="block identities"):
        paired_block_interval([1.0, 2.0], [0.0, 0.0], [0.0, float("nan")])


def test_block_interval_rejects_zero_repetitions():
    with pytest.raises(ContractError, match="repetitions"):
        paired_block_interval([1.0, 2.0], [0.0, 0.0], [0, 1], repetitions=0)


def test_block_interval_rejects_atom_matrix_as_geometry_axis():
    with pytest.raises(ContractError, match="one-dimensional"):
        paired_block_interval(np.ones((2, 3)), np.zeros((2, 3)), np.ones((2, 3)))


def test_unsigned_differences_do_not_wrap_at_large_offsets():
    first = np.array([2**63 + 1, 2**63 + 3], dtype=np.uint64)
    second = np.array([2**63 + 2, 2**63 + 4], dtype=np.uint64)
    result = paired_block_interval(first, second, [0, 1], repetitions=20)
    assert result["mean_improvement"] == -1.0
    assert result["lower_95"] == result["upper_95"] == -1.0


def test_large_finite_improvement_does_not_overflow_block_sums():
    result = paired_block_interval(
        [1e308, 1e308, 1e308, 1e308], [0.0] * 4, [0, 0, 1, 1], repetitions=40
    )
    assert result["mean_improvement"] == 1e308
    assert result["lower_95"] == result["upper_95"] == 1e308


def test_block_interval_matches_direct_repeated_geometry_oracle():
    rng = np.random.default_rng(764)
    blocks = rng.integers(0, 19, size=257)
    first = rng.normal(size=len(blocks))
    second = rng.normal(size=len(blocks))
    repetitions = 127
    seed = 91
    unique = np.unique(blocks)
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(repetitions, len(unique)))
    difference = first - second
    samples = []
    for row in draws:
        samples.append(np.concatenate([difference[blocks == unique[i]] for i in row]).mean())
    result = paired_block_interval(first, second, blocks, seed, repetitions)
    np.testing.assert_allclose(
        [result["mean_improvement"], result["lower_95"], result["upper_95"]],
        [difference.mean(), *np.quantile(samples, [0.025, 0.975])],
        rtol=1e-13,
        atol=1e-15,
    )


def test_large_block_population_keeps_seeded_resampling_reproducible():
    first = np.arange(513, dtype=float)
    second = np.zeros_like(first)
    blocks = np.arange(len(first))
    result = paired_block_interval(first, second, blocks, seed=7, repetitions=2001)
    indices = np.random.default_rng(7).integers(0, len(first), size=(2001, len(first)))
    np.testing.assert_allclose(
        [result["lower_95"], result["upper_95"]],
        np.quantile(first[indices].mean(axis=1), [0.025, 0.975]),
        rtol=1e-13,
    )


def test_signed_block_cancellation_is_order_independent_and_matches_exact_oracle():
    import math

    first = np.array([1e16, 1.0, -1e16, 3.0])
    second = np.zeros(4)
    blocks = np.array([0, 0, 0, 1])
    seed = 19
    repetitions = 127
    draws = np.random.default_rng(seed).integers(0, 2, size=(repetitions, 2))
    samples = []
    for row in draws:
        values = np.concatenate([first[blocks == i] for i in row])
        samples.append(math.fsum(values) / len(values))
    expected = [1.0, *np.quantile(samples, [0.025, 0.975])]
    for order in ([0, 1, 2, 3], [0, 2, 1, 3], [3, 2, 1, 0]):
        a, b, c = first[order], second[order], blocks[order]
        result = paired_block_interval(a, b, c, seed, repetitions)
        got = [result["mean_improvement"], result["lower_95"], result["upper_95"]]
        np.testing.assert_allclose(got, expected, rtol=1e-14, atol=0.0)


def test_mixed_integer_float_errors_retain_exact_small_paired_difference():
    base = 2**63
    first = np.array([base + 1, base + 1], dtype=np.uint64)
    second = np.array([float(base), float(base)])
    result = paired_block_interval(first, second, [0, 1], repetitions=20)
    assert result["mean_improvement"] == 1.0
    assert result["lower_95"] == result["upper_95"] == 1.0


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]])
def test_extreme_block_cancellation_preserves_representable_small_means(order):
    from fractions import Fraction

    first = np.array([1e308, -1e308, 1e-100, 2e-100])
    blocks = np.array([0, 0, 0, 1])
    seed, repetitions = 19, 127
    draws = np.random.default_rng(seed).integers(0, 2, size=(repetitions, 2))
    exact = []
    for row in draws:
        values = np.concatenate([first[blocks == i] for i in row])
        exact.append(float(sum(map(Fraction, values)) / len(values)))
    reference = [
        float(sum(map(Fraction, first)) / len(first)),
        *np.quantile(exact, [0.025, 0.975]),
    ]
    result = paired_block_interval(first[order], np.zeros(4), blocks[order], seed, repetitions)
    actual = [result["mean_improvement"], result["lower_95"], result["upper_95"]]
    np.testing.assert_allclose(actual, reference, rtol=1e-14, atol=0.0)


def test_extreme_signed_block_quantiles_remain_finite():
    first = np.array([1e308, 1e308, -1e308, -1e308])
    result = paired_block_interval(first, np.zeros(4), [0, 0, 1, 1], repetitions=127)
    assert result["mean_improvement"] == 0.0
    assert result["lower_95"] == -1e308
    assert result["upper_95"] == 1e308
