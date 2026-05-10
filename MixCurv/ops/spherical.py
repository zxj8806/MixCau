from __future__ import annotations

from typing import Any, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F

from .common import sqrt, e_i, expand_proj_dims
from .manifold import RadiusManifold


class Sphere(RadiusManifold):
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


def mu_0(shape: torch.Size, radius: Tensor, **kwargs: Any) -> Tensor:
    return e_i(i=0, shape=shape, **kwargs) * radius


def parallel_transport_mu0(v: Tensor, dst: Tensor, radius: Tensor) -> Tensor:
    coef = torch.sum(dst * v, dim=-1, keepdim=True) / (radius * (radius + dst[..., 0:1]))
    right = torch.cat((dst[..., 0:1] + radius, dst[..., 1:]), dim=-1)
    return v - coef * right


def inverse_parallel_transport_mu0(x: Tensor, src: Tensor, radius: Tensor) -> Tensor:
    coef = x[..., 0:1] / (radius + src[..., 0:1])
    right = torch.cat((src[..., 0:1] + radius, src[..., 1:]), dim=-1)
    return x - coef * right


def exp_map_mu0(x: Tensor, radius: Tensor) -> Tensor:
    assert x.shape[-1] >= 2
    x_spatial = x[..., 1:]
    x_norm = torch.norm(x_spatial, p=2, keepdim=True, dim=-1) / radius
    x_normed = F.normalize(x_spatial, p=2, dim=-1) * radius
    return torch.cat((torch.cos(x_norm) * radius, torch.sin(x_norm) * x_normed), dim=-1)


def inverse_exp_map_mu0(x: Tensor, radius: Tensor) -> Tensor:
    alpha = x[..., 0:1] / radius
    coef = torch.acos(torch.clamp(alpha, min=-1.0, max=1.0)) / sqrt(1.0 - alpha**2)
    diff = torch.cat((x[..., 0:1] - alpha * radius, x[..., 1:]), dim=-1)
    return coef * diff
