from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd


class geometry_graph_data(object):
    def __init__(self, name: str = "geo-chain-mixed") -> None:
        self.name = name
        self._supported = {
            "geo-chain-euclid",
            "geo-chain-hyper",
            "geo-chain-mixed",
        }

    def _rng(self, seed: int | None):
        return np.random.default_rng(seed)

    def _build_renderer(self, rng: np.random.Generator, input_dim: int, obs_dim: int):
        hidden_dim = max(obs_dim, 24)
        W1 = rng.normal(scale=0.7, size=(input_dim, hidden_dim))
        b1 = rng.normal(scale=0.2, size=(hidden_dim,))
        W2 = rng.normal(scale=0.5, size=(hidden_dim, obs_dim))
        b2 = rng.normal(scale=0.1, size=(obs_dim,))
        return W1, b1, W2, b2

    def _render_observations(self, latent_features, W1, b1, W2, b2, rng, observation_noise):
        hidden = np.tanh(latent_features @ W1 + b1)
        obs = hidden @ W2 + b2
        obs = obs + rng.normal(scale=observation_noise, size=obs.shape)
        return obs

    def _euclidean_block(self, c1, u1):
        return np.stack([
            c1,
            0.5 * c1**2 + 0.2 * u1,
        ], axis=1)

    def _hyperbolic_block(self, c1, c2, u2):
        radial_raw = 0.9 + 0.7 * np.tanh(c2) + 0.15 * u2
        radial = np.tanh(np.maximum(radial_raw, 0.05))
        angle = 0.8 * c1 + 0.5 * u2
        return np.stack([
            radial * np.cos(angle),
            radial * np.sin(angle),
        ], axis=1)

    def _spherical_projected_block(self, c1, c2, c3, u3):
        alpha = 0.8 * np.tanh(1.1 * c3 + 0.35 * c2)
        phase = 0.7 * c1 - 0.25 * u3
        radius = np.tan(0.5 * alpha)
        return np.stack([
            radius * np.cos(phase),
            radius * np.sin(phase),
        ], axis=1)

    def _latent_chain(self, num_samples, rng):
        u1 = rng.normal(0.0, 1.0, size=num_samples)
        u2 = rng.normal(0.0, 1.0, size=num_samples)
        u3 = rng.normal(0.0, 1.0, size=num_samples)

        c1 = u1
        c2 = 1.2 * c1 + 0.6 * np.tanh(1.5 * c1) + 0.4 * u2
        c3 = 0.5 * c2 + 0.7 * np.sin(c2) + 0.5 * u3
        return c1, c2, c3, u1, u2, u3

    def _build_feature_bank(self, c1, c2, c3, u1, u2, u3):
        e_block = self._euclidean_block(c1, u1)
        h_block = self._hyperbolic_block(c1, c2, u2)
        s_block = self._spherical_projected_block(c1, c2, c3, u3)

        if self.name == "geo-chain-euclid":
            features = np.concatenate([e_block, 0.0 * h_block, 0.0 * s_block], axis=1)
            block_info = {
                "euclidean": {"dim": 2, "active": True},
                "hyperbolic": {"dim": 2, "active": False},
                "spherical_projected": {"dim": 2, "active": False},
            }
        elif self.name == "geo-chain-hyper":
            features = np.concatenate([0.5 * e_block, h_block, 0.0 * s_block], axis=1)
            block_info = {
                "euclidean": {"dim": 2, "active": True},
                "hyperbolic": {"dim": 2, "active": True},
                "spherical_projected": {"dim": 2, "active": False},
            }
        elif self.name == "geo-chain-mixed":
            features = np.concatenate([e_block, h_block, s_block], axis=1)
            block_info = {
                "euclidean": {"dim": 2, "active": True},
                "hyperbolic": {"dim": 2, "active": True},
                "spherical_projected": {"dim": 2, "active": True},
            }
        else:
            raise ValueError(f"{self.name!r}")
        return features, block_info

    def _counterfactual_latents(self, c1, c2, c3, u1, u2, u3, intervention):
        if "c1" in intervention:
            c1_cf = np.full_like(c1, fill_value=float(intervention["c1"]))
            c2_cf = 1.2 * c1_cf + 0.6 * np.tanh(1.5 * c1_cf) + 0.4 * u2
            c3_cf = 0.5 * c2_cf + 0.7 * np.sin(c2_cf) + 0.5 * u3
        elif "c2" in intervention:
            c1_cf = c1.copy()
            c2_cf = np.full_like(c2, fill_value=float(intervention["c2"]))
            c3_cf = 0.5 * c2_cf + 0.7 * np.sin(c2_cf) + 0.5 * u3
        else:
            raise ValueError(f"{intervention}")
        return c1_cf, c2_cf, c3_cf

    def generate(
        self,
        num_samples: int = 100,
        seed: int | None = None,
        observation_dim: int = 16,
        observation_noise: float = 0.03,
    ):
        if self.name not in self._supported:
            raise ValueError(f"{self.name!r}")

        rng = self._rng(seed)
        c1, c2, c3, u1, u2, u3 = self._latent_chain(num_samples=num_samples, rng=rng)
        base_features, geometry_blocks = self._build_feature_bank(c1, c2, c3, u1, u2, u3)

        W1, b1, W2, b2 = self._build_renderer(rng=rng, input_dim=base_features.shape[1], obs_dim=observation_dim)
        obs = self._render_observations(base_features, W1, b1, W2, b2, rng=rng, observation_noise=observation_noise)

        observation_columns = [f"obs_{i:02d}" for i in range(observation_dim)]
        latent_columns = ["c1", "c2", "c3"]
        graph = nx.DiGraph([("c1", "c2"), ("c2", "c3")])

        interventions = [
            {"c1": -1.0},
            {"c1": 0.0},
            {"c1": 1.0},
            {"c2": -1.0},
            {"c2": 0.0},
            {"c2": 1.0},
        ]

        cf_obs_frames = []
        cf_latent_frames = []
        for intervention in interventions:
            c1_cf, c2_cf, c3_cf = self._counterfactual_latents(c1, c2, c3, u1, u2, u3, intervention=intervention)
            cf_features, _ = self._build_feature_bank(c1_cf, c2_cf, c3_cf, u1, u2, u3)
            cf_obs = self._render_observations(
                cf_features,
                W1,
                b1,
                W2,
                b2,
                rng=rng,
                observation_noise=observation_noise,
            )
            cf_obs_frames.append(pd.DataFrame(cf_obs, columns=observation_columns))
            cf_latent_frames.append(pd.DataFrame(np.stack([c1_cf, c2_cf, c3_cf], axis=1), columns=latent_columns))

        data = pd.DataFrame(obs, columns=observation_columns)
        latent_factual = pd.DataFrame(np.stack([c1, c2, c3], axis=1), columns=latent_columns)

        metadata = {
            "observation_columns": observation_columns,
            "latent_columns": latent_columns,
            "interventions": interventions,
            "geometry_blocks": geometry_blocks,
            "latent_factual": latent_factual,
            "latent_counterfactuals": cf_latent_frames,
        }
        return data, cf_obs_frames, graph, metadata
