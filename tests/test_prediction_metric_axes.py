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
