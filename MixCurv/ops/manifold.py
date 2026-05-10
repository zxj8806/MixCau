from __future__ import annotations

from typing import Any, Callable

import torch
from torch import Tensor


class Manifold:
    def exp_map_mu0(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def inverse_exp_map_mu0(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def parallel_transport_mu0(self, x: Tensor, dst: Tensor) -> Tensor:
        raise NotImplementedError

    def inverse_parallel_transport_mu0(self, x: Tensor, src: Tensor) -> Tensor:
        raise NotImplementedError

    def mu_0(self, shape: torch.Size, **kwargs: Any) -> Tensor:
        raise NotImplementedError

    @property
    def radius(self) -> Tensor:
        raise NotImplementedError

    @property
    def curvature(self) -> Tensor:
        raise NotImplementedError


class RadiusManifold(Manifold):
    def __init__(self, radius: Callable[[], Tensor]):
        super().__init__()
        self._radius = radius

    @property
    def radius(self) -> Tensor:
        return torch.clamp(torch.relu(self._radius()), min=1e-8, max=1e8)

    @property
    def curvature(self) -> Tensor:
        return 1.0 / self.radius.pow(2)
