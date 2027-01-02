from dataclasses import replace

import numpy as np
import pytest
import torch

from asterion.contracts.errors import ContractError, ResourceError
from asterion.contracts.geometry import Chemistry, Geometry, collate
from asterion.contracts.units import ACCELERATION, KCAL_MOL_TO_EV, KINETIC_ENERGY
from asterion.graphs.radial import smooth_cutoff
from asterion.graphs.radius import NeighborCache, RadiusGraph


def test_independent_si_units():
    assert abs(KCAL_MOL_TO_EV - 0.0433641042418) < 1e-12
    assert abs(ACCELERATION - 0.009648533202185) < 1e-15
    assert abs(KINETIC_ENERGY * ACCELERATION - 1) < 1e-15


@pytest.mark.parametrize(
    "chemistry",
    [
        Chemistry(charge=1),
        Chemistry(multiplicity=3),
        Chemistry(periodic=True),
        Chemistry(elements=(2,)),
    ],
)
def test_unsupported_chemistry(geometry, chemistry):
    with pytest.raises(ContractError):
        replace(geometry, chemistry=chemistry).validate()


@pytest.mark.parametrize("seed", range(30))
def test_independent_radius_graph(seed):
    rng = np.random.default_rng(seed)
    geometries = [Geometry(np.ones(n, dtype=int), rng.normal(size=(n, 3)), str(n)) for n in (3, 7)]
    batch = collate(geometries)
    cutoff = 0.5 + rng.random() * 3
    edges = RadiusGraph(cutoff, block_size=2)(batch)
    expected = []
    for target in range(len(batch.numbers)):
        for source in range(len(batch.numbers)):
            if source != target and batch.graph[source] == batch.graph[target]:
                distance = np.linalg.norm(
                    batch.positions[source].numpy() - batch.positions[target].numpy()
                )
                if distance < cutoff:
                    expected.append((target, source))
    assert list(zip(edges.target.tolist(), edges.source.tolist())) == expected


def test_cache_skin_and_batch_invalidation(geometry):
    cache = NeighborCache(2.0, 0.4)
    cache(collate([geometry]))
    moved = replace(geometry, positions=geometry.positions + 0.05)
    cache(collate([moved]))
    assert cache.rebuilds == 1
    cache(collate([replace(geometry, positions=geometry.positions + 0.2)]))
    assert cache.rebuilds == 2
    cache(collate([geometry, geometry]))
    assert cache.rebuilds == 3


def test_resource_bound(geometry):
    with pytest.raises(ResourceError):
        RadiusGraph(5, maximum_edges=1)(collate([geometry]))


@pytest.mark.parametrize("radius", [0.0, 5.0, 5.01])
def test_cutoff_second_derivatives(radius):
    r = torch.tensor([radius], dtype=torch.float64, requires_grad=True)
    value = smooth_cutoff(r, 5)
    first = torch.autograd.grad(value.sum(), r, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), r)[0]
    assert first.abs().max() < 1e-12 and second.abs().max() < 1e-12


@pytest.mark.parametrize(
    "delta",
    [
        [3.0, float(np.nextafter(np.float32(4), np.float32(-np.inf))), 0.0],
        [3.0, 4.0, 0.0],
        [3.0, float(np.nextafter(np.float32(4), np.float32(np.inf))), 0.0],
        [float(np.nextafter(np.float32(5), np.float32(-np.inf))), 0.0, 0.0],
        [5.0, 0.0, 0.0],
        [float(np.nextafter(np.float32(5), np.float32(np.inf))), 0.0, 0.0],
        [float(np.nextafter(np.float32(3), np.float32(-np.inf))), 4.0, 0.0],
        [float(np.nextafter(np.float32(3), np.float32(np.inf))), 4.0, 0.0],
    ],
)
def test_float32_radius_boundary_agrees_with_cached_graph(delta):
    from fractions import Fraction

    geometry = Geometry(np.ones(2, dtype=int), np.array([[0.0, 0.0, 0.0], delta]), "boundary")
    batch = collate([geometry], dtype=torch.float32)
    # Compare exact squared distances of the *stored* binary32 values.
    squared = sum(
        (Fraction(float(a)) - Fraction(float(b))) ** 2
        for a, b in zip(batch.positions[0], batch.positions[1])
    )
    expected = 2 if squared < 25 else 0
    direct = RadiusGraph(5.0)(batch)
    cache = NeighborCache(5.0, 0.4)
    cached = cache(batch)
    assert (direct.size, cached.size) == (expected, expected)
    assert torch.equal(direct.source, cached.source)
    assert torch.equal(direct.target, cached.target)
    # A geometry within the skin can cross the active cutoff without a
    # topology rebuild; both paths still choose the same directed edges.
    moved = replace(geometry, positions=np.array([[0.0, 0.0, 0.0], [3.0, 4.01, 0.0]]))
    moved_batch = collate([moved], dtype=torch.float32)
    assert cache(moved_batch).size == RadiusGraph(5.0)(moved_batch).size
    expected_rebuilds = 2 if abs(delta[0] - 3.0) > 0.2 else 1
    assert cache.rebuilds == expected_rebuilds


def test_neighbor_cache_validates_active_cutoff_not_only_buffered_cutoff():
    with pytest.raises(ContractError):
        NeighborCache(-0.1, skin=0.5)
    with pytest.raises(ContractError):
        NeighborCache(0.0, skin=0.5)


@pytest.mark.parametrize("dtype,scale", [(torch.float32, 1e20), (torch.float64, 1e200)])
@pytest.mark.parametrize("cached", [False, True])
def test_radius_geometry_norm_remains_finite_with_derivatives(dtype, scale, cached):
    import math

    geometry = Geometry(
        np.ones(2, dtype=int), np.array([[0.0, 0.0, 0.0], [3 * scale, 4 * scale, 0.0]]), "scale"
    )
    batch = collate([geometry], dtype=dtype)
    batch.positions.requires_grad_(True)
    graph = NeighborCache(6 * scale, skin=scale) if cached else RadiusGraph(6 * scale)
    edges = graph(batch)
    assert edges.size == 2
    assert edges.distance.dtype == dtype
    x, y = map(float, batch.positions[1, :2])
    r = math.hypot(x, y)
    assert torch.isfinite(edges.distance).all()
    assert torch.allclose(edges.distance, torch.full_like(edges.distance, r), rtol=2e-6, atol=0)
    grad = torch.autograd.grad(edges.distance.sum(), batch.positions, create_graph=True)[0]
    assert float(grad[1, 0].detach()) == pytest.approx(2 * x / r, rel=2e-6)
    assert float(grad[1, 1].detach()) == pytest.approx(2 * y / r, rel=2e-6)
    second = torch.autograd.grad(grad[1, 0], batch.positions)[0]
    assert float(second[1, 0].detach()) == pytest.approx(2 * (y / r) ** 2 / r, rel=3e-5, abs=0)


@pytest.mark.parametrize("cached", [False, True])
def test_radius_geometry_rejects_unrepresentable_model_distance(cached):
    geometry = Geometry(
        np.ones(2, dtype=int), np.array([[0.0, 0.0, 0.0], [3e38, 3e38, 0.0]]), "scale"
    )
    batch = collate([geometry], dtype=torch.float32)
    graph = NeighborCache(6e38, skin=1e38) if cached else RadiusGraph(6e38)
    with pytest.raises(ContractError, match="unrepresentable edge geometry"):
        graph(batch)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_geometry_collision_check_matches_stored_coordinate_oracle(dtype):
    import math

    for delta, threshold in [
        ([1e-4, 0, 0], 1e-8),
        ([3e-4, 4e-4, 0], 4.9e-4),
        ([3e-4, 4e-4, 0], 5.1e-4),
        ([0, 0, 0], 1e-8),
    ]:
        positions = np.array([[0, 0, 0], delta], dtype=dtype)
        geometry = Geometry(np.ones(2, dtype=int), positions, "collision-oracle")
        distance = math.hypot(*(float(x) for x in positions[1]))
        if distance < threshold:
            with pytest.raises(ContractError, match="coincident atoms"):
                geometry.validate(minimum_distance=threshold)
        else:
            assert geometry.validate(minimum_distance=threshold) is geometry


@pytest.mark.parametrize(
    "distance, threshold, rejected",
    [
        (1e-200, 0.5e-200, False),
        (1e-200, 2e-200, True),
        (1e200, 0.5e200, False),
        (1e200, 2e200, True),
    ],
)
def test_geometry_collision_check_is_scale_stable(distance, threshold, rejected):
    geometry = Geometry(
        np.ones(2, dtype=int), np.array([[0, 0, 0], [distance, 0, 0]]), "scale-collision"
    )
    with np.errstate(over="raise", invalid="raise"):
        if rejected:
            with pytest.raises(ContractError, match="coincident atoms"):
                geometry.validate(minimum_distance=threshold)
        else:
            assert geometry.validate(minimum_distance=threshold) is geometry


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -1.0])
def test_geometry_rejects_invalid_collision_threshold(geometry, threshold):
    with pytest.raises(ContractError, match="minimum distance"):
        geometry.validate(minimum_distance=threshold)
