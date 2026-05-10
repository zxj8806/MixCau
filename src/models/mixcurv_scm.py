from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from MixCurv.ops.euclidean import Euclidean
from MixCurv.ops.hyperbolics import Hyperboloid
from MixCurv.ops.spherical_projected import StereographicallyProjectedSphere


@dataclass(frozen=True)
class BlockSpec:
    kind: str
    dim: int


class _FixedRadiusManifold(nn.Module):
    def __init__(self, kind: str, radius: float = 1.0) -> None:
        super().__init__()
        self.kind = kind
        self.register_buffer('_radius', torch.tensor(float(radius), dtype=torch.float32))
        if kind == 'e':
            self.manifold = Euclidean()
        elif kind == 'h':
            self.manifold = Hyperboloid(lambda: self._radius)
        elif kind == 'd':
            self.manifold = StereographicallyProjectedSphere(lambda: self._radius)
        else:
            raise ValueError(f'Unsupported block kind: {kind}')

    def forward(self, tangent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.manifold.exp_map_mu0(tangent)
        inv = self.manifold.inverse_exp_map_mu0(z)
        if self.kind == 'h':
            inv = inv[..., 1:]
        return z, inv


class _SmallMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, depth: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = in_dim
        for _ in range(max(depth - 1, 1)):
            layers.extend([nn.Linear(current, hidden_dim), nn.ReLU()])
            current = hidden_dim
        layers.append(nn.Linear(current, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _GaussianHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, min_std: float = 5e-2) -> None:
        super().__init__()
        self.shared = _SmallMLP(in_dim, hidden_dim, hidden_dim, depth=2)
        self.mean = nn.Linear(hidden_dim, 1)
        self.logstd = nn.Linear(hidden_dim, 1)
        self.min_std = min_std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        mean = self.mean(h)
        std = F.softplus(self.logstd(h)) + self.min_std
        return mean, std


class _ResidualFlowLayer1D(nn.Module):

    def __init__(self, cond_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = _SmallMLP(cond_dim, hidden_dim, 3, depth=2)

    def _params(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(cond)
        raw_beta, raw_alpha, gamma = raw[:, :1], raw[:, 1:2], raw[:, 2:3]
        beta = F.softplus(raw_beta) + 0.5
        alpha = 0.95 * torch.tanh(raw_alpha) / beta
        return alpha, beta, gamma

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha, beta, gamma = self._params(cond)
        u = beta * x + gamma
        t = torch.tanh(u)
        y = x + alpha * t
        derivative = 1.0 + alpha * beta * (1.0 - t.pow(2))
        logabsdet = torch.log(torch.clamp(derivative, min=1e-6))
        return y, logabsdet

    def inverse(self, y: torch.Tensor, cond: torch.Tensor, iters: int = 40) -> tuple[torch.Tensor, torch.Tensor]:
        low = torch.full_like(y, -12.0)
        high = torch.full_like(y, 12.0)
        for _ in range(iters):
            mid = 0.5 * (low + high)
            f_mid, _ = self.forward(mid, cond)
            go_right = f_mid < y
            low = torch.where(go_right, mid, low)
            high = torch.where(go_right, high, mid)
        x = 0.5 * (low + high)
        _y_check, logabsdet = self.forward(x, cond)
        return x, logabsdet


class _ConditionalResidualFlow1D(nn.Module):
    def __init__(self, cond_dim: int, hidden_dim: int, num_layers: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            _ResidualFlowLayer1D(cond_dim, hidden_dim) for _ in range(num_layers)
        ])

    def forward(self, eps: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = eps
        logdet = torch.zeros_like(eps)
        for layer in self.layers:
            z, ld = layer(z, cond)
            logdet = logdet + ld
        return z, logdet

    def inverse(self, value: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = value
        logdet = torch.zeros_like(value)
        for layer in reversed(self.layers):
            z, ld = layer.inverse(z, cond)
            logdet = logdet + ld
        return z, logdet

    def nll(self, value: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        eps, logdet = self.inverse(value, cond)
        base = 0.5 * (eps.pow(2) + math.log(2.0 * math.pi))
        return base - logdet


class _TangentConditionalFlowNoise(nn.Module):

    def __init__(self, cond_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.flow = _ConditionalResidualFlow1D(cond_dim=cond_dim, hidden_dim=hidden_dim, num_layers=2)

    def sample(self, mean: torch.Tensor, std: torch.Tensor, cond: torch.Tensor, eps: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if eps is None:
            eps = torch.randn_like(mean)
        residual, _ = self.flow(eps, cond)
        child = mean + std * residual
        return child, residual, eps

    def invert_to_eps(self, child: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = (child - mean) / torch.clamp(std, min=1e-6)
        eps, logdet = self.flow.inverse(residual, cond)
        return eps, logdet

    def nll(self, child: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        residual = (child - mean) / torch.clamp(std, min=1e-6)
        base_nll = self.flow.nll(residual, cond)
        return base_nll + torch.log(torch.clamp(std, min=1e-6))


def parse_latent_spec(spec: str) -> list[BlockSpec]:
    parts = [p.strip() for p in spec.split(',') if p.strip()]
    if not parts:
        raise ValueError('')
    parsed: list[BlockSpec] = []
    for part in parts:
        m = re.fullmatch(r'([ehd])(\d+)', part)
        if m is None:
            raise ValueError(f'{part!r}')
        parsed.append(BlockSpec(kind=m.group(1), dim=int(m.group(2))))
    return parsed


def _pairwise_sq_dists(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True).transpose(0, 1)
    d2 = x2 + y2 - 2.0 * x @ y.transpose(0, 1)
    return torch.clamp(d2, min=0.0)


def _median_bandwidth(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        d2_xx = _pairwise_sq_dists(x, x)
        d2_yy = _pairwise_sq_dists(y, y)
        d2_xy = _pairwise_sq_dists(x, y)
        vals = torch.cat([d2_xx.reshape(-1), d2_yy.reshape(-1), d2_xy.reshape(-1)])
        vals = vals[torch.isfinite(vals) & (vals > 0)]
        if vals.numel() == 0:
            return torch.tensor(1.0, device=x.device, dtype=x.dtype)
        bw = torch.sqrt(torch.median(vals))
        return torch.clamp(bw, min=torch.tensor(1e-3, device=x.device, dtype=x.dtype))


def rbf_mmd_torch(x: torch.Tensor, y: torch.Tensor, bandwidth: torch.Tensor | None = None) -> torch.Tensor:
    if bandwidth is None:
        bandwidth = _median_bandwidth(x, y)
    gamma = 1.0 / (2.0 * bandwidth.pow(2))
    k_xx = torch.exp(-gamma * _pairwise_sq_dists(x, x))
    k_yy = torch.exp(-gamma * _pairwise_sq_dists(y, y))
    k_xy = torch.exp(-gamma * _pairwise_sq_dists(x, y))
    return k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()


class GeometryAwareLatentSCM(nn.Module):

    def __init__(
        self,
        latent_spec: str = 'e2,h2,d2',
        hidden_dim: int = 64,
        lr: float = 1e-3,
        epochs: int = 200,
        batch_size: int = 64,
        device: str = 'cpu',
        recon_weight: float = 0.75,
        latent_weight: float = 2.0,
        structural_weight: float = 1.0,
        geometry_weight: float = 0.2,
        cf_latent_weight: float = 1.0,
        cf_obs_weight: float = 2.0,
        int_dist_weight: float = 1.0,
        obs_dist_weight: float = 0.25,
        transition_nll_weight: float = 3.0,
        seed: int = 0,
        curriculum_fraction: float = 0.35,
    ) -> None:
        super().__init__()
        self.latent_spec = latent_spec
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.recon_weight = recon_weight
        self.latent_weight = latent_weight
        self.structural_weight = structural_weight
        self.geometry_weight = geometry_weight
        self.cf_latent_weight = cf_latent_weight
        self.cf_obs_weight = cf_obs_weight
        self.int_dist_weight = int_dist_weight
        self.obs_dist_weight = obs_dist_weight
        self.transition_nll_weight = transition_nll_weight
        self.seed = seed
        self.curriculum_fraction = curriculum_fraction
        self.device = torch.device(device)

        self.blocks = parse_latent_spec(latent_spec)
        if len(self.blocks) != 3:
            raise ValueError(
                ''
                f'got {latent_spec!r}.'
            )
        self.total_tangent_dim = sum(block.dim for block in self.blocks)
        self._geometry_blocks = nn.ModuleList([_FixedRadiusManifold(block.kind) for block in self.blocks])
        self._block_projectors = nn.ModuleList([
            _SmallMLP(1, hidden_dim, block.dim, depth=2) for block in self.blocks
        ])

        self.obs_encoder: nn.Module | None = None
        self.shared_state_head: nn.Module | None = None
        self.c1_head: nn.Module | None = None
        self.c2_head: nn.Module | None = None
        self.c3_head: nn.Module | None = None
        self.obs_decoder: nn.Module | None = None
        self.f2_head = _GaussianHead(1, hidden_dim)
        self.f3_head = _GaussianHead(1, hidden_dim)
        self.noise2 = _TangentConditionalFlowNoise(cond_dim=1, hidden_dim=hidden_dim)
        self.noise3 = _TangentConditionalFlowNoise(cond_dim=1, hidden_dim=hidden_dim)

        self.obs_columns: list[str] | None = None
        self.latent_columns = ['c1', 'c2', 'c3']
        self._fitted = False

        self.register_buffer('x_mean', torch.zeros(1, 1))
        self.register_buffer('x_std', torch.ones(1, 1))
        self.register_buffer('c_mean', torch.zeros(1, 3))
        self.register_buffer('c_std', torch.ones(1, 3))
        self.register_buffer('u1_mean', torch.zeros(1, 1))
        self.register_buffer('u1_std', torch.ones(1, 1))
        self.u1_bank: torch.Tensor | None = None
        self.eps2_bank: torch.Tensor | None = None
        self.eps3_bank: torch.Tensor | None = None

        self.to(self.device)

    def _set_seed(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def _maybe_build(self, obs_dim: int) -> None:
        if self.obs_encoder is not None:
            return
        self.obs_encoder = _SmallMLP(obs_dim, self.hidden_dim, self.hidden_dim, depth=3)
        self.shared_state_head = _SmallMLP(self.hidden_dim, self.hidden_dim, self.hidden_dim, depth=2)
        self.c1_head = nn.Linear(self.hidden_dim, 1)
        self.c2_head = nn.Linear(self.hidden_dim, 1)
        self.c3_head = nn.Linear(self.hidden_dim, 1)
        self.obs_decoder = _SmallMLP(self.total_tangent_dim, self.hidden_dim, obs_dim, depth=3)
        self.to(self.device)

    def _standardize_x(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.x_mean) / self.x_std

    def _destandardize_x(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.x_std + self.x_mean

    def _standardize_c(self, c: torch.Tensor) -> torch.Tensor:
        return (c - self.c_mean) / self.c_std

    def _destandardize_c(self, c: torch.Tensor) -> torch.Tensor:
        return c * self.c_std + self.c_mean

    def _state_to_geometry(self, c_std: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = []
        cycle_terms = []
        norms = []
        for i, (projector, block_module) in enumerate(zip(self._block_projectors, self._geometry_blocks)):
            scalar = c_std[:, i:i+1]
            tangent = projector(scalar)
            z, inv = block_module(tangent)
            parts.append(inv)
            cycle_terms.append(torch.mean((inv - tangent) ** 2))
            norms.append(torch.mean(torch.norm(z, dim=-1)))
        features = torch.cat(parts, dim=-1)
        diagnostics = {
            'geometry_cycle': torch.stack(cycle_terms).mean(),
            'geometry_norm': torch.stack(norms).mean(),
        }
        return features, diagnostics

    def _encode_states(self, x_std: torch.Tensor) -> torch.Tensor:
        assert self.obs_encoder is not None and self.shared_state_head is not None
        assert self.c1_head is not None and self.c2_head is not None and self.c3_head is not None
        h = self.obs_encoder(x_std)
        shared = self.shared_state_head(h)
        c1 = self.c1_head(shared)
        c2 = self.c2_head(shared)
        c3 = self.c3_head(shared)
        return torch.cat([c1, c2, c3], dim=-1)

    def _f2_params(self, c1_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.f2_head(c1_std)

    def _f3_params(self, c2_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.f3_head(c2_std)

    def _forward_from_c_std(self, c_std: torch.Tensor) -> dict[str, torch.Tensor]:
        assert self.obs_decoder is not None
        geom_features, diagnostics = self._state_to_geometry(c_std)
        x_std_recon = self.obs_decoder(geom_features)
        c2_mean, c2_std = self._f2_params(c_std[:, 0:1])
        c3_mean, c3_std = self._f3_params(c_std[:, 1:2])
        return {
            'c_std_hat': c_std,
            'x_std_recon': x_std_recon,
            'c2_mean': c2_mean,
            'c2_std': c2_std,
            'c3_mean': c3_mean,
            'c3_std': c3_std,
            **diagnostics,
        }

    def forward(self, x_std: torch.Tensor) -> dict[str, torch.Tensor]:
        c_std = self._encode_states(x_std)
        return self._forward_from_c_std(c_std)

    def _normalize_intervention_value(self, value: float, idx: int) -> torch.Tensor:
        raw = torch.tensor([[float(value)]], device=self.device)
        return (raw - self.c_mean[:, idx:idx+1]) / self.c_std[:, idx:idx+1]

    def _sample_child2(self, c1: torch.Tensor, eps: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self._f2_params(c1)
        child, residual, eps = self.noise2.sample(mean, std, c1, eps=eps)
        return child, mean, std, eps

    def _sample_child3(self, c2: torch.Tensor, eps: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self._f3_params(c2)
        child, residual, eps = self.noise3.sample(mean, std, c2, eps=eps)
        return child, mean, std, eps

    def _invert_child2(self, c1: torch.Tensor, c2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self._f2_params(c1)
        return self.noise2.invert_to_eps(c2, mean, std, c1)

    def _invert_child3(self, c2: torch.Tensor, c3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self._f3_params(c2)
        return self.noise3.invert_to_eps(c3, mean, std, c2)

    def _transition_nll(self, c_std: torch.Tensor) -> torch.Tensor:
        nll2 = self.noise2.nll(c_std[:, 1:2], *self._f2_params(c_std[:, 0:1]), c_std[:, 0:1])
        nll3 = self.noise3.nll(c_std[:, 2:3], *self._f3_params(c_std[:, 1:2]), c_std[:, 1:2])
        return nll2.mean() + nll3.mean()

    def _cf_c_std_from_base(self, base_c_std: torch.Tensor, eps2: torch.Tensor, eps3: torch.Tensor, intervention: dict[str, float]) -> torch.Tensor:
        if 'c1' in intervention:
            c1_cf = self._normalize_intervention_value(float(intervention['c1']), idx=0).expand(base_c_std.shape[0], 1)
            c2_cf, _m2, _s2, _ = self._sample_child2(c1_cf, eps=eps2)
            c3_cf, _m3, _s3, _ = self._sample_child3(c2_cf, eps=eps3)
        elif 'c2' in intervention:
            c1_cf = base_c_std[:, 0:1]
            c2_cf = self._normalize_intervention_value(float(intervention['c2']), idx=1).expand(base_c_std.shape[0], 1)
            c3_cf, _m3, _s3, _ = self._sample_child3(c2_cf, eps=eps3)
        else:
            raise ValueError(f'Unsupported intervention: {intervention}')
        return torch.cat([c1_cf, c2_cf, c3_cf], dim=-1)

    def _permute_noise(self, noise: torch.Tensor) -> torch.Tensor:
        perm = torch.randperm(noise.shape[0], device=noise.device)
        return noise.index_select(0, perm)

    def _sample_from_bank(self, bank: torch.Tensor, n: int, generator: torch.Generator | None) -> torch.Tensor:
        idx = torch.randint(0, bank.shape[0], (n,), generator=generator, device=bank.device)
        return bank.index_select(0, idx)

    def _sample_factual_c_std(
        self,
        n: int,
        base_c1: torch.Tensor | None = None,
        eps2_source: torch.Tensor | None = None,
        eps3_source: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if base_c1 is None:
            if self.u1_bank is None:
                c1 = self._sample_normal(self.u1_mean, self.u1_std, n, generator)
            else:
                c1 = self._sample_from_bank(self.u1_bank, n, generator)
        else:
            c1 = base_c1
        if eps2_source is None:
            if self.eps2_bank is None or self.eps3_bank is None:
                c2, _m2, _s2, _ = self._sample_child2(c1)
                c3, _m3, _s3, _ = self._sample_child3(c2)
                return torch.cat([c1, c2, c3], dim=-1)
            eps2 = self._sample_from_bank(self.eps2_bank, n, generator)
            eps3 = self._sample_from_bank(self.eps3_bank, n, generator)
        else:
            eps2 = self._permute_noise(eps2_source)
            eps3 = self._permute_noise(eps3_source if eps3_source is not None else eps2_source)
        c2, _m2, _s2, _ = self._sample_child2(c1, eps=eps2)
        c3, _m3, _s3, _ = self._sample_child3(c2, eps=eps3)
        return torch.cat([c1, c2, c3], dim=-1)

    def _sample_intervention_c_std(
        self,
        intervention: dict[str, float],
        n: int,
        base_c1: torch.Tensor | None = None,
        eps2_source: torch.Tensor | None = None,
        eps3_source: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if eps2_source is None:
            if self.eps2_bank is None or self.eps3_bank is None:
                raise RuntimeError('')
            eps2 = self._sample_from_bank(self.eps2_bank, n, generator)
            eps3 = self._sample_from_bank(self.eps3_bank, n, generator)
        else:
            eps2 = self._permute_noise(eps2_source)
            eps3 = self._permute_noise(eps3_source if eps3_source is not None else eps2_source)
        if 'c1' in intervention:
            c1 = self._normalize_intervention_value(float(intervention['c1']), idx=0).expand(n, 1)
            c2, _m2, _s2, _ = self._sample_child2(c1, eps=eps2)
            c3, _m3, _s3, _ = self._sample_child3(c2, eps=eps3)
        elif 'c2' in intervention:
            if base_c1 is None:
                if self.u1_bank is None:
                    raise RuntimeError('')
                c1 = self._sample_from_bank(self.u1_bank, n, generator)
            else:
                c1 = base_c1
            c2 = self._normalize_intervention_value(float(intervention['c2']), idx=1).expand(n, 1)
            c3, _m3, _s3, _ = self._sample_child3(c2, eps=eps3)
        else:
            raise ValueError(f'Unsupported intervention: {intervention}')
        return torch.cat([c1, c2, c3], dim=-1)

    def _curriculum_weights(self, epoch: int) -> dict[str, float]:
        warm_epochs = max(1, int(self.curriculum_fraction * self.epochs))
        alpha = min(epoch / warm_epochs, 1.0)
        start = {
            'recon': max(0.5, self.recon_weight),
            'latent': max(4.0, self.latent_weight),
            'struct': max(2.0, self.structural_weight),
            'geo': max(0.5, self.geometry_weight),
            'cf_latent': max(2.0, self.cf_latent_weight),
            'cf_obs': max(2.5, self.cf_obs_weight),
            'int_dist': max(2.0, self.int_dist_weight),
            'obs_dist': max(0.5, self.obs_dist_weight),
            'transition_nll': max(4.0, self.transition_nll_weight),
        }
        end = {
            'recon': self.recon_weight,
            'latent': self.latent_weight,
            'struct': self.structural_weight,
            'geo': self.geometry_weight,
            'cf_latent': self.cf_latent_weight,
            'cf_obs': self.cf_obs_weight,
            'int_dist': self.int_dist_weight,
            'obs_dist': self.obs_dist_weight,
            'transition_nll': self.transition_nll_weight,
        }
        return {k: (1 - alpha) * start[k] + alpha * end[k] for k in start}

    def fit(
        self,
        observations: pd.DataFrame,
        latents: pd.DataFrame,
        cf_observations: list[pd.DataFrame] | None = None,
        cf_latents: list[pd.DataFrame] | None = None,
        interventions: list[dict[str, float]] | None = None,
    ) -> dict[str, list[float]]:
        self._set_seed()
        self.obs_columns = list(observations.columns)
        x_np = observations.to_numpy(dtype=np.float32)
        c_np = latents[self.latent_columns].to_numpy(dtype=np.float32)
        self._maybe_build(obs_dim=x_np.shape[1])

        self.x_mean = torch.tensor(x_np.mean(axis=0, keepdims=True), device=self.device)
        self.x_std = torch.tensor(x_np.std(axis=0, keepdims=True) + 1e-6, device=self.device)
        self.c_mean = torch.tensor(c_np.mean(axis=0, keepdims=True), device=self.device)
        self.c_std = torch.tensor(c_np.std(axis=0, keepdims=True) + 1e-6, device=self.device)

        x = torch.tensor(x_np, device=self.device)
        c = torch.tensor(c_np, device=self.device)
        x_std_t = self._standardize_x(x)
        c_std_t = self._standardize_c(c)

        indices = torch.arange(len(x_std_t), device=self.device)
        loader = DataLoader(
            TensorDataset(indices, x_std_t, c_std_t),
            batch_size=min(self.batch_size, len(x_std_t)),
            shuffle=True,
        )
        optimizer = torch.optim.Adam(list(self.parameters()), lr=self.lr)
        history: dict[str, list[float]] = {
            'loss': [], 'recon': [], 'latent': [], 'struct': [], 'geo': [], 'cf_latent': [], 'cf_obs': [],
            'int_dist': [], 'obs_dist': [], 'transition_nll': []
        }

        cf_obs_std_tensors: list[torch.Tensor] = []
        cf_latent_std_tensors: list[torch.Tensor] = []
        if cf_observations is not None and cf_latents is not None and interventions is not None:
            cf_obs_std_tensors = [
                self._standardize_x(torch.tensor(frame[self.obs_columns].to_numpy(dtype=np.float32), device=self.device))
                for frame in cf_observations
            ]
            cf_latent_std_tensors = [
                self._standardize_c(torch.tensor(frame[self.latent_columns].to_numpy(dtype=np.float32), device=self.device))
                for frame in cf_latents
            ]

        for epoch in range(self.epochs):
            w = self._curriculum_weights(epoch)
            epoch_totals = {k: 0.0 for k in history}
            seen = 0
            self.train()
            for batch_idx, batch_x, batch_c in loader:
                optimizer.zero_grad(set_to_none=True)
                outputs = self.forward(batch_x)
                teacher_outputs = self._forward_from_c_std(batch_c)

                recon_pred = torch.mean((outputs['x_std_recon'] - batch_x) ** 2)
                recon_teacher = torch.mean((teacher_outputs['x_std_recon'] - batch_x) ** 2)
                recon = 0.5 * (recon_pred + recon_teacher)

                latent_loss = torch.mean((outputs['c_std_hat'] - batch_c) ** 2)
                struct_loss = torch.mean((teacher_outputs['c2_mean'] - batch_c[:, 1:2]) ** 2)
                struct_loss = struct_loss + torch.mean((teacher_outputs['c3_mean'] - batch_c[:, 2:3]) ** 2)
                geo_loss = 0.5 * (outputs['geometry_cycle'] + teacher_outputs['geometry_cycle'])
                transition_nll = self._transition_nll(batch_c)

                eps2_batch, _ld2 = self._invert_child2(batch_c[:, 0:1], batch_c[:, 1:2])
                eps3_batch, _ld3 = self._invert_child3(batch_c[:, 1:2], batch_c[:, 2:3])

                factual_c_sample = self._sample_factual_c_std(
                    n=batch_c.shape[0],
                    base_c1=batch_c[:, 0:1],
                    eps2_source=eps2_batch,
                    eps3_source=eps3_batch,
                )
                factual_x_sample = self._forward_from_c_std(factual_c_sample)['x_std_recon']
                obs_dist_loss = rbf_mmd_torch(factual_x_sample, batch_x)

                cf_latent_loss = torch.tensor(0.0, device=self.device)
                cf_obs_loss = torch.tensor(0.0, device=self.device)
                int_dist_loss = torch.tensor(0.0, device=self.device)
                if cf_obs_std_tensors:
                    for intervention, cf_obs_std, cf_latent_std in zip(interventions, cf_obs_std_tensors, cf_latent_std_tensors):
                        target_cf_latent = cf_latent_std.index_select(0, batch_idx)
                        target_cf_obs = cf_obs_std.index_select(0, batch_idx)
                        pred_cf_latent = self._cf_c_std_from_base(batch_c, eps2_batch, eps3_batch, intervention)
                        cf_latent_loss = cf_latent_loss + torch.mean((pred_cf_latent - target_cf_latent) ** 2)
                        pred_cf_obs = self._forward_from_c_std(pred_cf_latent)['x_std_recon']
                        cf_obs_loss = cf_obs_loss + torch.mean((pred_cf_obs - target_cf_obs) ** 2)

                        int_c_sample = self._sample_intervention_c_std(
                            intervention,
                            n=batch_c.shape[0],
                            base_c1=batch_c[:, 0:1] if 'c2' in intervention else None,
                            eps2_source=eps2_batch,
                            eps3_source=eps3_batch,
                        )
                        int_x_sample = self._forward_from_c_std(int_c_sample)['x_std_recon']
                        int_dist_loss = int_dist_loss + rbf_mmd_torch(int_x_sample, target_cf_obs)
                    scale = float(len(cf_obs_std_tensors))
                    cf_latent_loss = cf_latent_loss / scale
                    cf_obs_loss = cf_obs_loss / scale
                    int_dist_loss = int_dist_loss / scale

                loss = (
                    w['recon'] * recon +
                    w['latent'] * latent_loss +
                    w['struct'] * struct_loss +
                    w['geo'] * geo_loss +
                    w['cf_latent'] * cf_latent_loss +
                    w['cf_obs'] * cf_obs_loss +
                    w['int_dist'] * int_dist_loss +
                    w['obs_dist'] * obs_dist_loss +
                    w['transition_nll'] * transition_nll
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.parameters()), max_norm=5.0)
                optimizer.step()

                n = batch_x.shape[0]
                seen += n
                epoch_totals['loss'] += float(loss.item()) * n
                epoch_totals['recon'] += float(recon.item()) * n
                epoch_totals['latent'] += float(latent_loss.item()) * n
                epoch_totals['struct'] += float(struct_loss.item()) * n
                epoch_totals['geo'] += float(geo_loss.item()) * n
                epoch_totals['cf_latent'] += float(cf_latent_loss.item()) * n
                epoch_totals['cf_obs'] += float(cf_obs_loss.item()) * n
                epoch_totals['int_dist'] += float(int_dist_loss.item()) * n
                epoch_totals['obs_dist'] += float(obs_dist_loss.item()) * n
                epoch_totals['transition_nll'] += float(transition_nll.item()) * n

            for k in history:
                history[k].append(epoch_totals[k] / max(seen, 1))

        self.eval()
        with torch.no_grad():
            eps2, _ld2 = self._invert_child2(c_std_t[:, 0:1], c_std_t[:, 1:2])
            eps3, _ld3 = self._invert_child3(c_std_t[:, 1:2], c_std_t[:, 2:3])
            u1 = c_std_t[:, 0:1]
            self.u1_mean = u1.mean(dim=0, keepdim=True)
            self.u1_std = u1.std(dim=0, keepdim=True) + 1e-6
            self.u1_bank = u1.detach().clone()
            self.eps2_bank = eps2.detach().clone()
            self.eps3_bank = eps3.detach().clone()
        self._fitted = True
        return history

    def _obs_to_tensor(self, observations: pd.DataFrame | np.ndarray) -> torch.Tensor:
        if isinstance(observations, pd.DataFrame):
            arr = observations[self.obs_columns].to_numpy(dtype=np.float32)
        else:
            arr = np.asarray(observations, dtype=np.float32)
        return torch.tensor(arr, device=self.device)

    def predict_latents(self, observations: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError('')
        x = self._obs_to_tensor(observations)
        self.eval()
        with torch.no_grad():
            c_std_hat = self._encode_states(self._standardize_x(x))
            c_hat = self._destandardize_c(c_std_hat).cpu().numpy()
        return pd.DataFrame(c_hat, columns=self.latent_columns)

    def reconstruct_observations(self, observations: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        x = self._obs_to_tensor(observations)
        self.eval()
        with torch.no_grad():
            x_std = self._standardize_x(x)
            x_recon = self._destandardize_x(self.forward(x_std)['x_std_recon']).cpu().numpy()
        return pd.DataFrame(x_recon, columns=self.obs_columns)

    def _decode_from_c_std(self, c_std: torch.Tensor) -> pd.DataFrame:
        self.eval()
        with torch.no_grad():
            x_std = self._forward_from_c_std(c_std)['x_std_recon']
            x = self._destandardize_x(x_std).cpu().numpy()
        return pd.DataFrame(x, columns=self.obs_columns)

    def abduct_noises(self, observations: pd.DataFrame | np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._obs_to_tensor(observations)
        self.eval()
        with torch.no_grad():
            c_std_hat = self._encode_states(self._standardize_x(x))
            eps2, _ld2 = self._invert_child2(c_std_hat[:, 0:1], c_std_hat[:, 1:2])
            eps3, _ld3 = self._invert_child3(c_std_hat[:, 1:2], c_std_hat[:, 2:3])
            u1 = c_std_hat[:, 0:1]
        return c_std_hat, u1, eps2, eps3

    def counterfactual_latents(self, intervention: dict[str, float], factual_samples: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        c_std_hat, _u1, eps2, eps3 = self.abduct_noises(factual_samples)
        self.eval()
        with torch.no_grad():
            c_cf_std = self._cf_c_std_from_base(c_std_hat, eps2, eps3, intervention)
            c_cf = self._destandardize_c(c_cf_std).cpu().numpy()
        return pd.DataFrame(c_cf, columns=self.latent_columns)

    def counterfactual_samples(self, intervention: dict[str, float], factual_samples: pd.DataFrame | np.ndarray, seed: int = 42) -> pd.DataFrame:
        del seed
        c_cf = self.counterfactual_latents(intervention, factual_samples)
        c_cf_t = torch.tensor(c_cf.to_numpy(dtype=np.float32), device=self.device)
        c_cf_std = self._standardize_c(c_cf_t)
        return self._decode_from_c_std(c_cf_std)

    def _sample_normal(self, mean: torch.Tensor, std: torch.Tensor, n: int, generator: torch.Generator | None) -> torch.Tensor:
        eps = torch.randn((n, 1), generator=generator, device=self.device)
        return mean + std * eps

    def draw_samples(self, num_samples: int, seed: int = 42) -> pd.DataFrame:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        self.eval()
        with torch.no_grad():
            c_std = self._sample_factual_c_std(num_samples, generator=generator)
        return self._decode_from_c_std(c_std)

    def interventional_samples(self, intervention: dict[str, float], num_samples_to_draw: int, seed: int = 42) -> pd.DataFrame:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        self.eval()
        with torch.no_grad():
            c_std = self._sample_intervention_c_std(intervention, num_samples_to_draw, generator=generator)
        return self._decode_from_c_std(c_std)
