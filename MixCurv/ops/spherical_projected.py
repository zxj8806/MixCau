from __future__ import annotations

from typing import Any, Tuple

import torch
from torch import Tensor

from .manifold import RadiusManifold
from .common import sqrt

MIN_NORM = 1e-15


class StereographicallyProjectedSphere(RadiusManifold):
    def exp_map_mu0(self, x: Tensor) -> Tensor:
        return exp_map_mu0(x, radius=self.radius)

    def inverse_exp_map_mu0(self, x: Tensor) -> Tensor:
        return inverse_exp_map_mu0(x, radius=self.radius)

    def parallel_transport_mu0(self, x: Tensor, dst: Tensor) -> Tensor:
        return parallel_transport_mu0(x, dst, radius=self.radius)

    def inverse_parallel_transport_mu0(self, x: Tensor, src: Tensor) -> Tensor:
        return inverse_parallel_transport_mu0(x, src, radius=self.radius)

    def mu_0(self, shape: torch.Size, **kwargs: Any) -> Tensor:
        return torch.zeros(shape, **kwargs)


def _c(radius: Tensor) -> Tensor:
    return 1 / radius**2


def lambda_x_c(x: Tensor, c: Tensor, dim: int = -1, keepdim: bool = True) -> Tensor:
    return 2 / (1 + c * x.pow(2).sum(dim=dim, keepdim=keepdim)).clamp(min=MIN_NORM)


def lambda_x(x: Tensor, radius: Tensor, dim: int = -1, keepdim: bool = True) -> Tensor:
    return lambda_x_c(x, c=_c(radius), dim=dim, keepdim=keepdim)


def mob_add(x: Tensor, y: Tensor, K: Tensor) -> Tensor:
    xy = (x * y).sum(dim=-1, keepdim=True)
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    denom = 1 + 2 * K * xy + (K**2) * x2 * y2
    num = (1 + 2 * K * xy + K * y2) * x + (1 - K * x2) * y
    return num / denom.clamp_min(MIN_NORM)


def parallel_transport_mu0(x: Tensor, dst: Tensor, radius: Tensor) -> Tensor:
    return (2 / lambda_x(dst, radius)) * x


def inverse_parallel_transport_mu0(x: Tensor, src: Tensor, radius: Tensor) -> Tensor:
    return (lambda_x(src, radius) / 2) * x


def exp_map(x: Tensor, at_point: Tensor, radius: Tensor) -> Tensor:
    r = torch.norm(x, p=2, dim=-1, keepdim=True).clamp(min=MIN_NORM) / radius
    c = _c(radius)
    arg = r * lambda_x_c(at_point, c) / 2
    rhs = torch.tan(arg) * x / r
    return mob_add(at_point, rhs, c)


def exp_map_mu0(x: Tensor, radius: Tensor) -> Tensor:
    r = torch.norm(x, p=2, dim=-1, keepdim=True).clamp(min=MIN_NORM) / radius
    return torch.tan(r) * x / r


def inverse_exp_map(x: Tensor, at_point: Tensor, radius: Tensor) -> Tensor:
    c = _c(radius)
    mxpy = mob_add(-at_point, x, c)
    nmxpy = torch.norm(mxpy, p=2, dim=-1, keepdim=True).clamp(min=MIN_NORM) / radius
    normalized = mxpy / nmxpy
    return 2 / lambda_x_c(at_point, c=c) * torch.atan(nmxpy) * normalized


def inverse_exp_map_mu0(x: Tensor, radius: Tensor) -> Tensor:
    nx = torch.norm(x, p=2, dim=-1, keepdim=True).clamp(min=MIN_NORM) / radius
    normx = x / nx
    return torch.atan(nx) * normx
