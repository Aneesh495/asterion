import math

import torch
from torch import nn

from asterion.contracts.errors import ContractError


def smooth_cutoff(distance: torch.Tensor, cutoff: float):
    x = (distance / cutoff).clamp(0, 1)
    # The expanded quintic loses its positive tail through cancellation.
    # Near the cutoff, form the residual from the original distances
    # rather than subtracting a rounded quotient from one.
    remaining = ((cutoff - distance) / cutoff).clamp(0, 1)
    inner = 1 - x**3 * (10 - x * (15 - 6 * x))
    outer = remaining**3 * (1 + x * (3 + 6 * x))
    envelope = torch.where(x <= 0.5, inner, outer)
    return torch.where(distance < cutoff, envelope, torch.zeros_like(distance))


class RadialBasis(nn.Module):
    frequencies: torch.Tensor

    def __init__(self, count: int, cutoff: float, smooth=True):
        super().__init__()
        if count < 2 or cutoff <= 0:
            raise ContractError("invalid radial basis")
        self.count = count
        self.cutoff = cutoff
        self.smooth = smooth
        self.register_buffer(
            "frequencies", torch.arange(1, count + 1, dtype=torch.float64) * math.pi
        )

    def envelope(self, distance):
        if self.smooth:
            return smooth_cutoff(distance, self.cutoff)
        return (distance < self.cutoff).to(distance.dtype)

    def forward(self, distance):
        x = distance[:, None] / self.cutoff
        # sinc supplies its finite r=0 limit without a branch containing division by zero.
        return torch.sinc(x * self.frequencies[None] / math.pi) * self.frequencies[None]
