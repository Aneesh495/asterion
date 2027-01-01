"""Regression for exact geometry partition semantics."""

import unittest
import warnings

import numpy as np

from asterion.contracts.errors import ContractError
from asterion.evaluation.metrics import prediction_metrics


class TestPredictionMetricAxes(unittest.TestCase):
    def test_unsigned_descending_pointer_is_not_a_partition(self):
        energy = np.zeros(3)
        force = np.zeros((9, 3))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with self.assertRaisesRegex(ContractError, "nonempty geometry units"):
                prediction_metrics(
                    energy,
                    force,
                    energy,
                    force,
                    np.array([0, 6, 4, 9], dtype=np.uint64),
                )
        result = prediction_metrics(
            energy, force, energy, force, np.array([0, 3, 6, 9], dtype=np.uint64)
        )
        self.assertEqual(result["geometry_force_mae"], [0.0, 0.0, 0.0])

    def test_energy_and_force_have_explicit_geometry_axes(self):
        for energy, force in (
            (np.array(0.0), np.zeros((3, 3))),
            (np.zeros((1, 1)), np.zeros((3, 3))),
            (np.zeros(1), np.zeros(3)),
            (np.zeros(1), np.zeros((3, 2))),
        ):
            with self.subTest(energy=energy.shape, force=force.shape):
                with self.assertRaisesRegex(ContractError, "metric axes mismatch"):
                    prediction_metrics(energy, force, energy, force, [0, 3])

    def test_finite_metric_magnitudes_survive_square_and_sum_range(self):
        for scale in (1e-250, 1.0, 1e250, 1e308):
            with self.subTest(scale=scale), np.errstate(all="raise"):
                energy = np.array([scale, scale])
                force = np.array([[scale, 0.0, 0.0], [scale, scale, 0.0]])
                target_energy, target_force = np.zeros(2), np.zeros((2, 3))
                result = prediction_metrics(energy, force, target_energy, target_force, [0, 1, 2])
                self.assertAlmostEqual(result["energy_rmse_eV"] / scale, 1.0)
                self.assertAlmostEqual(result["energy_mae_eV"] / scale, 1.0)
                self.assertAlmostEqual(result["force_rmse_eV_angstrom"] / scale, np.sqrt(0.5))
                self.assertAlmostEqual(result["force_mae_eV_angstrom"] / scale, 0.5)

    def test_promotes_integer_residuals_before_subtraction(self):
        energy = np.array([0], dtype=np.uint8)
        force = np.zeros((1, 3), dtype=np.uint8)
        target = np.array([200], dtype=np.uint8)
        result = prediction_metrics(energy, force, target, force + 200, [0, 1])
        self.assertEqual(result["energy_rmse_eV"], 200.0)
        self.assertEqual(result["force_mae_eV_angstrom"], 200.0)


    def test_integer_and_mixed_residuals_survive_large_common_offsets(self):
        base = 2**63
        for targets in (
            np.array([base, base], dtype=np.uint64),
            np.array([float(base), float(base)]),
        ):
            energy = np.array([base + 1, base + 3], dtype=np.uint64)
            force = np.array(
                [[base + 1, base + 2, base + 3], [base + 3, base + 2, base + 1]], dtype=np.uint64
            )
            target_force = np.broadcast_to(targets[:, None], force.shape)
            result = prediction_metrics(energy, force, targets, target_force, [0, 1, 2])
            self.assertEqual(result["energy_mae_eV"], 2.0)
            self.assertAlmostEqual(result["energy_rmse_eV"], np.sqrt(5.0))
            self.assertEqual(result["geometry_force_mae"], [2.0, 2.0])
            self.assertAlmostEqual(result["force_rmse_eV_angstrom"], np.sqrt(14.0 / 3.0))
