"""Physical energy must not wrap integer squares before conversion."""

import unittest

import numpy as np

from asterion.contracts.errors import ContractError
from asterion.contracts.units import KINETIC_ENERGY, kinetic_energy


class KineticNumeric(unittest.TestCase):
    def test_integer_inputs_do_not_wrap(self):
        velocity = np.array([[2**32, 0, 0]], dtype=np.int64)
        expected = KINETIC_ENERGY * float(2**32) ** 2
        actual = kinetic_energy(velocity, np.array([2], dtype=np.int64))
        self.assertAlmostEqual(actual / expected, 1.0)

    def test_unrepresentable_energy_rejected(self):
        with np.errstate(over="ignore"), self.assertRaises(ContractError):
            kinetic_energy(np.array([[1e200, 0, 0]]), np.ones(1))
