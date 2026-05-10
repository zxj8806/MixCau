from __future__ import annotations

from typing import Any, Tuple

import torch
from torch import Tensor

from .manifold import Manifold


class Euclidean(Manifold):
    @property
    def radius(self) -> Tensor:
        return torch.tensor(0.0)

    @property
    def curvature(self) -> Tensor:
        return torch.tensor(0.0)

    def exp_map_mu0(self, x: Tensor) -> Tensor:
        return x / 2.0

    def inverse_exp_map_mu0(self, x: Tensor) -> Tensor:
        return 2.0 * x

    def parallel_transport_mu0(self, x: Tensor, dst: Tensor) -> Tensor:
        del dst
        return x

    def inverse_parallel_transport_mu0(self, x: Tensor, src: Tensor) -> Tensor:
        del src
        return x

    def mu_0(self, shape: torch.Size, **kwargs: Any) -> Tensor:
        return torch.zeros(shape, **kwargs)

    def sample_projection_mu0(self, x: Tensor, at_point: Tensor) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        pt = self.parallel_transport_mu0(x, at_point)
        xx = at_point + pt / 2.0
        return xx, (pt, x)

    def inverse_sample_projection_mu0(self, x_proj: Tensor, at_point: Tensor) -> Tuple[Tensor, Tensor]:
        pt = 2.0 * (x_proj - at_point)
        xx = self.inverse_parallel_transport_mu0(pt, at_point)
        return pt, xx
