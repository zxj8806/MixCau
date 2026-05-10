from __future__ import annotations

from typing import Any, Optional, Tuple
import math

import torch


eps = 1e-8
max_norm = 85.0
ln_2 = math.log(2.0)
ln_pi = math.log(math.pi)
ln_2pi = ln_2 + ln_pi


class LeakyClamp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, min: float, max: float) -> torch.Tensor:
        mask = x.ge(min) * x.le(max)
        ctx.save_for_backward(mask)
        return torch.clamp(x, min=min, max=max)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        (mask,) = ctx.saved_tensors
        mask = mask.type_as(grad_output)
        return grad_output * mask + grad_output * (1.0 - mask) * eps, None, None


def clamp(x: torch.Tensor, min: float = float('-inf'), max: float = float('inf')) -> torch.Tensor:
    return LeakyClamp.apply(x, min, max)


class Atanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        x = clamp(x, min=-1.0 + 4 * eps, max=1.0 - 4 * eps)
        ctx.save_for_backward(x)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_output / (1 - x**2)


def atanh(x: torch.Tensor) -> torch.Tensor:
    return Atanh.apply(x)


class Acosh(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        x = clamp(x, min=1.0 + eps)
        z = sqrt(x * x - 1.0)
        ctx.save_for_backward(z)
        return torch.log(x + z)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        (z,) = ctx.saved_tensors
        return grad_output / z


def acosh(x: torch.Tensor) -> torch.Tensor:
    return Acosh.apply(x)


def cosh(x: torch.Tensor) -> torch.Tensor:
    return torch.cosh(clamp(x, min=-max_norm, max=max_norm))


def sinh(x: torch.Tensor) -> torch.Tensor:
    return torch.sinh(clamp(x, min=-max_norm, max=max_norm))


def sqrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(clamp(x, min=1e-9))


def logsinh(x: torch.Tensor) -> torch.Tensor:
    x_exp = x.unsqueeze(dim=-1)
    signs = torch.cat((torch.ones_like(x_exp), -torch.ones_like(x_exp)), dim=-1)
    value = torch.cat((torch.zeros_like(x_exp), -2.0 * x_exp), dim=-1)
    return x + logsumexp_signs(value, dim=-1, signs=signs) - ln_2


def logsumexp_signs(value: torch.Tensor, dim: int = 0, keepdim: bool = False,
                    signs: Optional[torch.Tensor] = None) -> torch.Tensor:
    if signs is None:
        signs = torch.ones_like(value)
    m, _ = torch.max(value, dim=dim, keepdim=True)
    value0 = value - m
    if not keepdim:
        m = m.squeeze(dim)
    return m + torch.log(clamp(torch.sum(signs * torch.exp(value0), dim=dim, keepdim=keepdim), min=eps))


def e_i(i: int, shape: Tuple[int, ...], **kwargs: Any) -> torch.Tensor:
    e = torch.zeros(shape, **kwargs)
    e[..., i] = 1.0
    return e


def expand_proj_dims(x: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros(x.shape[:-1] + torch.Size([1]), device=x.device, dtype=x.dtype)
    return torch.cat((zeros, x), dim=-1)
