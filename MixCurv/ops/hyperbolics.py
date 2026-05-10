from __future__ import annotations

from typing import Any, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F

from .common import acosh, cosh, sinh, sqrt, logsinh, e_i, expand_proj_dims
from .manifold import RadiusManifold


class Hyperboloid(RadiusManifold):
    @property
    def curvature(self) -> Tensor:
        return -super().curvature

    def exp_map_mu0(self, x: Tensor) -> Tensor:
        return exp_map_mu0(expand_proj_dims(x), radius=self.radius)

    def inverse_exp_map_mu0(self, x: Tensor) -> Tensor:
        return inverse_exp_map_mu0(x, radius=self.radius)

    def parallel_transport_mu0(self, x: Tensor, dst: Tensor) -> Tensor:
        return parallel_transport_mu0(x, dst, radius=self.radius)

    def inverse_parallel_transport_mu0(self, x: Tensor, src: Tensor) -> Tensor:
        return inverse_parallel_transport_mu0(x, src, radius=self.radius)

    def mu_0(self, shape: torch.Size, **kwargs: Any) -> Tensor:
        return mu_0(shape, radius=self.radius, **kwargs)


def _logdet(u: Tensor, radius: Tensor) -> Tensor:
    r = lorentz_norm(u, dim=-1) / radius
    n = u.shape[-1] - 1
    return (n - 1) * (torch.log(radius) + logsinh(r) - torch.log(r.clamp_min(1e-8)))


def mu_0(shape: Tuple[int, ...], radius: Tensor, **kwargs: Any) -> Tensor:
    return e_i(i=0, shape=shape, **kwargs) * radius


def lorentz_product(x: Tensor, y: Tensor, keepdim: bool = False, dim: int = -1) -> Tensor:
    m = x * y
    if keepdim:
        return torch.sum(m, dim=dim, keepdim=True) - 2 * m[..., 0:1]
    return torch.sum(m, dim=dim, keepdim=False) - 2 * m[..., 0]


def lorentz_norm(x: Tensor, **kwargs: Any) -> Tensor:
    return sqrt(lorentz_product(x, x, **kwargs))


def parallel_transport_mu0(x: Tensor, dst: Tensor, radius: Tensor) -> Tensor:
    denom = radius * (radius + dst[..., 0:1])
    lp = lorentz_product(dst, x, keepdim=True)
    coef = lp / denom
    right = torch.cat((dst[..., 0:1] + radius, dst[..., 1:]), dim=-1)
    return x + coef * right


def inverse_parallel_transport_mu0(x: Tensor, src: Tensor, radius: Tensor) -> Tensor:
    denom = radius + src[..., 0:1]
    lp = -x[..., 0:1]
    coef = lp / denom
    right = torch.cat((src[..., 0:1] + radius, src[..., 1:]), dim=-1)
    return x + coef * right


def exp_map_mu0(x: Tensor, radius: Tensor) -> Tensor:
    assert x.shape[-1] >= 2
    x_spatial = x[..., 1:]
    x_norm = torch.norm(x_spatial, p=2, keepdim=True, dim=-1).clamp_min(1e-8) / radius
    x_normed = x_spatial / x_norm.clamp_min(1e-8)
    return torch.cat((cosh(x_norm) * radius, sinh(x_norm) * x_normed), dim=-1)


def inverse_exp_map_mu0(x: Tensor, radius: Tensor) -> Tensor:
    alpha = (x[..., 0:1] / radius).clamp_min(1.0 + 1e-6)
    coef = acosh(alpha) / sqrt((alpha**2 - 1.0).clamp_min(1e-8))
    diff = torch.cat((x[..., 0:1] - alpha * radius, x[..., 1:]), dim=-1)
    return coef * diff
