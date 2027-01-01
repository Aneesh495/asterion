from decimal import Decimal, localcontext
from types import SimpleNamespace

import numpy as np
import pytest

from asterion.acquisition.analysis import (
    interval,
    paired_policy_outcomes,
    round_cost,
    selected_diversity,
)
from asterion.acquisition.policy import choose
from asterion.artifacts.acquisition_analysis import (
    verify_cost,
    verify_diversity,
    verify_interval,
    verify_paired_policies,
)
from asterion.artifacts.io import atomic_npz, read_json, write_json
from asterion.contracts.errors import ContractError, IntegrityError
from asterion.contracts.geometry import Chemistry
from asterion.data.dataset import CoordinatePool
from asterion.data.splits import geometry_descriptors


def test_clock_interval_rejects_unobserved_or_reverse_work():
    with pytest.raises(ContractError, match="increasing"):
        interval(20, 10)


def test_clock_verifier_rejects_duration_edited_without_raw_clock():
    record = interval(1, 1000000001)
    record["seconds"] = 2
    with pytest.raises(IntegrityError, match="clock readings"):
        verify_interval(record)


def test_clock_verifier_rejects_phase_outside_its_round():
    with pytest.raises(IntegrityError, match="escapes"):
        verify_interval(interval(5, 1000000005), interval(10, 1000000010))


@pytest.fixture
def measured_cost(tmp_path):
    members = [f"round-0-member-{member}" for member in (1, 2, 3)]
    for member in members:
        write_json(
            tmp_path / member / "history.json",
            [
                {"elapsed_seconds": 0.1, "updates": 2, "examples_processed": 8},
                {"elapsed_seconds": 0.2, "updates": 4, "examples_processed": 16},
            ],
        )
    calls = [interval(1000000000 * i + 1, 1000000000 * (i + 1) + 1) for i in range(3)]
    cost = round_cost(
        tmp_path,
        0,
        interval(1, 5000000001),
        calls,
        None,
        interval(3000000001, 4000000001),
        interval(4000000001, 4500000001),
    )
    return tmp_path, {"round": 0, "members": members, "cost": cost}


def test_cost_checker_reconstructs_retained_member_counts(measured_cost):
    root, row = measured_cost
    verify_cost(root, row)
    assert row["cost"]["completed_optimizer_updates"] == 12
    assert row["cost"]["processed_training_examples"] == 48


def test_cost_checker_rejects_inflated_updates_with_coherent_summary_file(measured_cost):
    root, row = measured_cost
    row["cost"]["completed_optimizer_updates"] += 1
    write_json(root / "cost-0.json", row["cost"])
    with pytest.raises(IntegrityError, match="total cost"):
        verify_cost(root, row)


def test_cost_checker_rejects_removed_member_work(measured_cost):
    root, row = measured_cost
    row["cost"]["members"].pop()
    write_json(root / "cost-0.json", row["cost"])
    with pytest.raises(IntegrityError, match="committee member"):
        verify_cost(root, row)


def test_diversity_recomputes_permitted_coordinate_descriptors():
    coordinates = np.zeros((8, 2, 3))
    coordinates[:, 1, 0] = np.linspace(0.8, 1.2, 8)
    pool = CoordinatePool(
        np.array([6, 1]), coordinates, np.arange(8), "fixture", "bond", Chemistry()
    )
    descriptors = geometry_descriptors(pool, tuple(range(8)))
    result = selected_diversity(descriptors, range(8), [0, 2, 7])
    verify_diversity(
        result,
        coordinates,
        pool.numbers,
        list(range(8)),
        ["bond:fixture:0", "bond:fixture:2", "bond:fixture:7"],
    )
    assert result["mean_pairwise_descriptor_distance"] > result["mean_nearest_descriptor_distance"]


def test_diversity_rejects_repeated_selected_identity():
    with pytest.raises(ContractError, match="unique allowed"):
        selected_diversity(np.ones((3, 2)), range(3), [0, 0])


@pytest.fixture
def policy_arrays(tmp_path):
    pool = SimpleNamespace(original_indices=np.array([0, 1, 1000, 1001]))
    outcomes = []
    for policy, error in (
        ("uniform", [1.0, 1.0, 2.0, 2.0]),
        ("diversity", [0.8, 0.8, 1.7, 1.7]),
        ("uncertainty-diversity", [1.2, 1.2, 1.8, 1.8]),
    ):
        atomic_npz(
            tmp_path / policy / "uncertainty-evaluation-0.npz",
            identities=np.array([f"ethanol:fixture:{i}" for i in range(4)]),
            errors=error,
        )
        outcomes.append(
            {
                "molecule": "ethanol",
                "trial": 1,
                "budget": 100,
                "policy": policy,
                "round": 0,
                "path": policy,
            }
        )
    data = tmp_path / "author.npz"
    atomic_npz(data, old_indices=pool.original_indices)
    paired_policy_outcomes(tmp_path, outcomes, {"ethanol": pool})
    return tmp_path, outcomes, {"rmd17_ethanol.npz": data}


def test_paired_policies_preserve_geometry_weighting_and_temporal_blocks(policy_arrays):
    root, outcomes, data = policy_arrays
    verify_paired_policies(root, outcomes, data)
    saved = read_json(root / "paired-policy-outcomes.json")
    assert len(saved) == 2 and saved[0]["paired_interval"]["blocks"] == 2


def test_paired_policies_rejects_false_improvement_after_summary_rewrite(policy_arrays):
    root, outcomes, data = policy_arrays
    saved = read_json(root / "paired-policy-outcomes.json")
    saved[0]["paired_interval"]["mean_improvement"] += 1
    write_json(root / "paired-policy-outcomes.json", saved)
    with pytest.raises(IntegrityError, match="retained temporal blocks"):
        verify_paired_policies(root, outcomes, data)


def test_paired_policies_rejects_missing_control_arm(policy_arrays):
    root, outcomes, _ = policy_arrays
    with pytest.raises(ContractError, match="all three controls"):
        paired_policy_outcomes(
            root, outcomes[1:], {"ethanol": SimpleNamespace(original_indices=np.arange(4))}
        )


def _decimal_descriptor_distances(descriptors, selected):
    with localcontext() as context:
        context.prec = 1100
        rows = [[Decimal.from_float(float(value)) for value in row] for row in descriptors]
        count = Decimal(len(rows))
        mean = [sum(col) / count for col in zip(*rows)]
        spread = [
            max((sum((value - center) ** 2 for value in col) / count).sqrt(), Decimal("0.000001"))
            for col, center in zip(zip(*rows), mean)
        ]

        def distance(i, j):
            return sum(((a - b) / s) ** 2 for a, b, s in zip(rows[i], rows[j], spread)).sqrt()

        nearest = [min(distance(i, j) for j in selected if j != i) for i in selected]
        pairwise = [distance(i, j) for i in selected for j in selected if i != j]
        return float(sum(nearest) / len(nearest)), float(sum(pairwise) / len(pairwise))


def test_descriptor_report_remains_finite_for_adjacent_extreme_values():
    high = 1e308
    adjacent = np.nextafter(high, np.inf)
    descriptors = np.array(
        [[high, -high, 2e-7], [adjacent, high, 4e-7], [np.nextafter(adjacent, np.inf), 0.0, 1e-7]]
    )
    expected = _decimal_descriptor_distances(descriptors, [0, 1, 2])
    with np.errstate(over="ignore", invalid="ignore"):
        result = selected_diversity(descriptors, range(3), [0, 1, 2])
    actual = [
        result["mean_nearest_descriptor_distance"],
        result["mean_pairwise_descriptor_distance"],
    ]
    print("Extreme descriptor observations:", actual, "decimal:", expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)


def test_policy_novelty_preserves_adjacent_large_descriptor_gaps():
    first = 1e308
    second = np.nextafter(first, np.inf)
    descriptors = np.array([[first], [second], [np.nextafter(second, np.inf)]])
    expected = _decimal_descriptor_distances(descriptors, [0, 2])[1]
    choice = choose([0, 1, 2], descriptors, [0], 1, "diversity", seed=4)
    assert choice.rows == [2]
    print("Extreme novelty:", choice.novelty[0], "decimal:", expected)
    assert choice.novelty[0] == pytest.approx(expected, rel=1e-13, abs=0)


def test_verifier_reconstructs_extreme_finite_bond_lengths_without_square_overflow():
    first = 1e200
    second = np.nextafter(first, np.inf)
    lengths = np.array([first, second, np.nextafter(second, np.inf)])
    coordinates = np.zeros((3, 2, 3))
    coordinates[:, 1, 0] = lengths
    pool = CoordinatePool(
        np.array([6, 1]), coordinates, np.arange(3), "fixture", "bond", Chemistry()
    )
    expected = _decimal_descriptor_distances(lengths[:, None], [0, 1, 2])
    with np.errstate(over="ignore", invalid="ignore"):
        descriptors = geometry_descriptors(pool, range(3))
    np.testing.assert_array_equal(descriptors[:, 0], lengths)
    saved = selected_diversity(descriptors, range(3), [0, 1, 2])
    np.testing.assert_allclose(
        [saved["mean_nearest_descriptor_distance"], saved["mean_pairwise_descriptor_distance"]],
        expected,
        rtol=1e-13,
        atol=0,
    )
    verify_diversity(
        saved,
        coordinates,
        pool.numbers,
        list(range(3)),
        ["bond:fixture:0", "bond:fixture:1", "bond:fixture:2"],
    )
    saved["mean_pairwise_descriptor_distance"] *= 1.01
    with pytest.raises(IntegrityError, match="coordinate"):
        verify_diversity(
            saved,
            coordinates,
            pool.numbers,
            list(range(3)),
            ["bond:fixture:0", "bond:fixture:1", "bond:fixture:2"],
        )


def test_unrepresentable_physical_bond_length_is_rejected():
    coordinates = np.array([[[-np.finfo(float).max, 0, 0], [np.finfo(float).max, 0, 0]]])
    pool = CoordinatePool(
        np.array([6, 1]), coordinates, np.arange(1), "fixture", "bond", Chemistry()
    )
    with pytest.raises(ContractError, match="unrepresentable"):
        geometry_descriptors(pool, [0])


def test_descriptor_absolute_floor_is_not_replaced_by_relative_scaling():
    descriptors = np.array([[0.0, 0.0], [1e-220, 2e-7], [2e-220, 5e-7]])
    expected = _decimal_descriptor_distances(descriptors, [0, 2])
    result = selected_diversity(descriptors, range(3), [0, 2])
    np.testing.assert_allclose(
        [result["mean_nearest_descriptor_distance"], result["mean_pairwise_descriptor_distance"]],
        expected,
        rtol=1e-13,
        atol=0,
    )
    tiny = selected_diversity(descriptors[:, :1], range(3), [0, 2])
    assert tiny["mean_pairwise_descriptor_distance"] == pytest.approx(2e-214, rel=1e-13, abs=0)
