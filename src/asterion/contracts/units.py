"""Physical units derived from SI definitions, never fitted to trajectory behavior."""

import numpy as np

from asterion.contracts.errors import ContractError

ELECTRON_VOLT_J = 1.602176634e-19
AVOGADRO = 6.02214076e23
ATOMIC_MASS_KG = 1.66053906892e-27
ANGSTROM_M = 1e-10
FEMTOSECOND_S = 1e-15
BOLTZMANN_J_K = 1.380649e-23
KCAL_MOL_TO_EV = 4184.0 / AVOGADRO / ELECTRON_VOLT_J
ACCELERATION = ELECTRON_VOLT_J * FEMTOSECOND_S**2 / (ATOMIC_MASS_KG * ANGSTROM_M**2)
KINETIC_ENERGY = 1.0 / ACCELERATION
BOLTZMANN_EV_K = BOLTZMANN_J_K / ELECTRON_VOLT_J
MASSES = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}
SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O"}


def masses(numbers: np.ndarray) -> np.ndarray:
    numbers = np.asarray(numbers)
    if numbers.ndim != 1 or not len(numbers) or numbers.dtype.kind not in "iu":
        raise ContractError("atomic masses require a nonempty integer element vector")
    try:
        return np.array([MASSES[int(z)] for z in numbers], dtype=np.float64)
    except KeyError as error:
        raise ContractError(f"unsupported mass for element {error.args[0]}") from error


def convert_labels(energy: np.ndarray, force: np.ndarray, units: str):
    if units == "kcal/mol":
        return energy * KCAL_MOL_TO_EV, force * KCAL_MOL_TO_EV
    if units == "eV":
        return energy.copy(), force.copy()
    raise ContractError(f"unknown energy/force units {units}")


def _validated_velocity_mass(velocity, mass):
    velocity, mass = np.asarray(velocity), np.asarray(mass)
    if mass.ndim != 1 or not len(mass) or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ContractError("finite positive mass vector required")
    if velocity.shape != (len(mass), 3):
        raise ContractError("velocity must have shape [atoms,3]")
    if not np.isfinite(velocity).all():
        raise ContractError("finite physical velocities required")
    return np.asarray(velocity, dtype=np.float64), np.asarray(mass, dtype=np.float64)


def kinetic_energy(velocity: np.ndarray, mass: np.ndarray) -> float:
    v64, m64 = _validated_velocity_mass(velocity, mass)
    # Convert integer arrays before multiplying or squaring, so NumPy cannot
    # wrap intermediate arithmetic in the input dtype.
    with np.errstate(over="ignore", invalid="ignore"):
        energy = float(0.5 * KINETIC_ENERGY * np.sum(m64[:, None] * v64**2))
    if not np.isfinite(energy):
        raise ContractError("finite representable kinetic energy required")
    return energy


def temperature(velocity: np.ndarray, mass: np.ndarray, removed_dof: int = 3) -> float:
    velocity, mass = np.asarray(velocity), np.asarray(mass)
    if removed_dof not in {0, 3}:
        raise ContractError("temperature supports total or center-of-mass-removed kinetic degrees")
    velocity, mass = _validated_velocity_mass(velocity, mass)
    dof = 3 * len(mass) - removed_dof
    if dof <= 0:
        raise ContractError("temperature requires positive degrees of freedom")
    if removed_dof == 3:
        # Work in an anchored frame, preserving small representable relative
        # velocities before computing the weighted center. Never reconstruct
        # the large absolute COM and then subtract it from each atom.
        with np.errstate(over="ignore", invalid="ignore"):
            relative = velocity - velocity[:1]
            weight = mass / np.max(mass)
            center = np.sum(weight[:, None] * relative, axis=0) / np.sum(weight)
            velocity = relative - center
    return 2 * kinetic_energy(velocity, mass) / (dof * BOLTZMANN_EV_K)


def thermal_velocities(numbers: np.ndarray, kelvin: float, seed: int) -> np.ndarray:
    if not np.isfinite(kelvin) or kelvin < 0 or len(numbers) < 2:
        raise ContractError("thermal initialization requires >=2 atoms and nonnegative temperature")
    mass = masses(numbers)
    rng = np.random.default_rng(seed)
    scale = np.sqrt(BOLTZMANN_EV_K * kelvin * ACCELERATION / mass)
    velocity = rng.normal(size=(len(numbers), 3)) * scale[:, None]
    velocity -= np.sum(mass[:, None] * velocity, axis=0) / mass.sum()
    observed = temperature(velocity, mass)
    if kelvin > 0 and observed > 0:
        velocity *= np.sqrt(kelvin / observed)
    return velocity
