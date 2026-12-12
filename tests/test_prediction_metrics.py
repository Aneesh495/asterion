import numpy as np
import pytest

from asterion.contracts.errors import ContractError
from asterion.evaluation.metrics import prediction_metrics


def labels():
    force = np.zeros((9, 3))
    target = np.ones((9, 3))
    target[4:] = 100.0
    return np.zeros(2), force, np.zeros(2), target


def test_force_mae_averages_each_geometry_over_all_its_atoms():
    energy, force, target_energy, target_force = labels()
    result = prediction_metrics(energy, force, target_energy, target_force, [0, 4, 9])
    assert result["geometry_force_mae"] == [1.0, 100.0]
    assert result["force_mae_eV_angstrom"] == 50.5
    assert result["atoms"] == 9


@pytest.mark.parametrize(
    "pointers",
    [
        [0, 2, 4],  # stops short of the atom axis: atoms 4..8 would be silently dropped
        [0, 4, 12],  # runs past the atom axis
        [0, 0, 9],  # empty geometry would average to NaN
        [1, 4, 9],  # does not start at atom 0
        [0, 4.5, 9],  # fractional boundary
        [0, 9],  # fewer geometries than energies
    ],
)
def test_pointers_must_partition_the_atom_axis(pointers):
    energy, force, target_energy, target_force = labels()
    with pytest.raises(ContractError, match="nonempty geometry units"):
        prediction_metrics(energy, force, target_energy, target_force, pointers)
