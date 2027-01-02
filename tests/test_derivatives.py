import numpy as np
import pytest
import torch

from asterion.contracts.geometry import collate
from asterion.evaluation.checks import force_difference, hessian_difference


@pytest.mark.parametrize("step", [1e-4, 1e-5, 2e-6])
def test_force_central_energy(model, geometry, step):
    assert force_difference(model, geometry, step)["relative"] < 1e-4


@pytest.mark.parametrize("seed", range(4))
def test_hessian_direction(model, geometry, seed):
    direction = np.random.default_rng(seed).normal(size=geometry.positions.shape)
    direction /= np.linalg.norm(direction)
    assert hessian_difference(model, geometry, direction)["relative"] < 1e-4


def test_genuine_force_loss_double_backward(model, geometry):
    before = {key: value.detach().clone() for key, value in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    energy, force = model(collate([geometry]), create_graph=True)
    force_loss = (force - torch.ones_like(force) * 0.1).square().mean()
    force_loss.backward()
    gradient = sum(p.grad.square().sum().item() for p in model.parameters() if p.grad is not None)
    assert gradient > 1e-12
    optimizer.step()
    assert any(not torch.equal(before[k], p.detach()) for k, p in model.named_parameters())


def test_quintic_cutoff_preserves_value_and_derivatives_near_boundary():
    from asterion.graphs.radial import smooth_cutoff

    failures = []
    for dtype, tolerance in ((torch.float32, 2e-5), (torch.float64, 2e-11)):
        for cutoff in (1.0, 3.5):
            end = torch.tensor(cutoff, dtype=dtype)
            interior = torch.nextafter(end, torch.tensor(0.0, dtype=dtype))
            distances = torch.tensor(
                [
                    0.1 * cutoff,
                    0.5 * cutoff,
                    0.9 * cutoff,
                    0.9999 * cutoff,
                    interior.item(),
                    cutoff,
                ],
                dtype=dtype,
                requires_grad=True,
            )
            observed = smooth_cutoff(distances, cutoff)
            gradient = torch.autograd.grad(observed.sum(), distances, create_graph=True)[0]
            curvature = torch.autograd.grad(gradient.sum(), distances)[0]
            for d, got, first, second in zip(
                distances.tolist(), observed.tolist(), gradient.tolist(), curvature.tolist()
            ):
                u = d / cutoff
                r = (cutoff - d) / cutoff
                expected = r**3 * (1 + 3 * u + 6 * u * u)
                slope = -30 * u * u * r * r / cutoff
                bend = -60 * u * r * (1 - 2 * u) / (cutoff * cutoff)
                for label, actual, reference in (
                    ("value", got, expected),
                    ("gradient", first, slope),
                    ("curvature", second, bend),
                ):
                    bound = tolerance * abs(reference)
                    if reference == 0.0 and d < cutoff:
                        bound = tolerance
                    if abs(actual - reference) > bound:
                        failures.append((str(dtype), cutoff, d, label, actual, reference))
    assert not failures, failures
