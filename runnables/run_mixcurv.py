from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from datasets.geo_synthetic import geometry_graph_data
from models.mixcurv_scm import GeometryAwareLatentSCM
from utils.metrics import mmd, rf
from utils.paths import get_experiment_paths

DEFAULT_SPECS = ['e2,h2,d2']


def _split_frame(frame: pd.DataFrame, n_train: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return frame.iloc[:n_train].reset_index(drop=True), frame.iloc[n_train:].reset_index(drop=True)


def evaluate_single_model(
    model: GeometryAwareLatentSCM,
    eval_obs: pd.DataFrame,
    eval_latents: pd.DataFrame,
    cf_eval_obs: list[pd.DataFrame],
    interventions: list[dict[str, float]],
    seed: int,
) -> dict:
    latent_pred = model.predict_latents(eval_obs)
    recon_obs = model.reconstruct_observations(eval_obs)
    sample_obs = model.draw_samples(num_samples=len(eval_obs), seed=seed)

    results = {
        'factual_latent_mse': float(np.mean((latent_pred.to_numpy() - eval_latents.to_numpy()) ** 2)),
        'factual_recon_mse': float(np.mean((recon_obs.to_numpy() - eval_obs.to_numpy()) ** 2)),
        'observational_mmd': float(mmd(eval_obs.to_numpy(), sample_obs.to_numpy())),
        'observational_rf': float(rf(eval_obs.to_numpy(), sample_obs.to_numpy())),
    }

    int_mmd = []
    int_rf = []
    cf_obs_mse = []
    cf_obs_mae = []
    for intervention, cf_truth in zip(interventions, cf_eval_obs):
        int_samples = model.interventional_samples(intervention, num_samples_to_draw=len(eval_obs), seed=seed)
        cf_pred = model.counterfactual_samples(intervention, factual_samples=eval_obs, seed=seed)
        int_mmd.append(float(mmd(cf_truth.to_numpy(), int_samples.to_numpy())))
        int_rf.append(float(rf(cf_truth.to_numpy(), int_samples.to_numpy())))
        cf_obs_mse.append(float(np.mean((cf_truth.to_numpy() - cf_pred.to_numpy()) ** 2)))
        cf_obs_mae.append(float(np.mean(np.abs(cf_truth.to_numpy() - cf_pred.to_numpy()))))

    results.update(
        {
            'interventional_mmd_avg': float(np.mean(int_mmd)),
            'interventional_mmd_all': int_mmd,
            'interventional_rf_avg': float(np.mean(int_rf)),
            'interventional_rf_all': int_rf,
            'counterfactual_obs_mse_avg': float(np.mean(cf_obs_mse)),
            'counterfactual_obs_mse_all': cf_obs_mse,
            'counterfactual_obs_mae_avg': float(np.mean(cf_obs_mae)),
            'counterfactual_obs_mae_all': cf_obs_mae,
        }
    )
    return results


def run_experiment(
    dataset: str,
    num_samples: int,
    latent_specs: list[str],
    epochs: int,
    seed: int,
    hidden_dim: int,
    lr: float,
    batch_size: int,
    output_dir: str | None,
    recon_weight: float,
    latent_weight: float,
    structural_weight: float,
    geometry_weight: float,
    cf_latent_weight: float,
    cf_obs_weight: float,
    int_dist_weight: float,
    obs_dist_weight: float,
    transition_nll_weight: float,
) -> dict:
    paths = get_experiment_paths('geo', output_dir=output_dir)
    generator = geometry_graph_data(name=dataset)
    obs, cf_obs, _graph, metadata = generator.generate(num_samples=num_samples, seed=seed)
    latent_factual = metadata['latent_factual']
    latent_counterfactuals = metadata['latent_counterfactuals']
    interventions = metadata['interventions']
    n_train = num_samples // 2
    train_obs, eval_obs = _split_frame(obs, n_train)
    train_latent, eval_latent = _split_frame(latent_factual, n_train)
    cf_train_obs = [_split_frame(frame, n_train)[0] for frame in cf_obs]
    cf_eval_obs = [_split_frame(frame, n_train)[1] for frame in cf_obs]
    cf_train_latent = [_split_frame(frame, n_train)[0] for frame in latent_counterfactuals]

    summary = {
        'dataset': dataset,
        'num_samples': num_samples,
        'train_samples': n_train,
        'eval_samples': len(eval_obs),
        'seed': seed,
        'latent_specs': latent_specs,
        'weights': {
            'recon': recon_weight,
            'latent': latent_weight,
            'structural': structural_weight,
            'geometry': geometry_weight,
            'cf_latent': cf_latent_weight,
            'cf_obs': cf_obs_weight,
            'int_dist': int_dist_weight,
            'obs_dist': obs_dist_weight,
            'transition_nll': transition_nll_weight,
        },
        'results': {},
    }

    for latent_spec in latent_specs:
        print(f'\n=== Training mixcurv model: {latent_spec} ===')
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = GeometryAwareLatentSCM(
            latent_spec=latent_spec,
            hidden_dim=hidden_dim,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            device=device,
            seed=seed,
            recon_weight=recon_weight,
            latent_weight=latent_weight,
            structural_weight=structural_weight,
            geometry_weight=geometry_weight,
            cf_latent_weight=cf_latent_weight,
            cf_obs_weight=cf_obs_weight,
            int_dist_weight=int_dist_weight,
            obs_dist_weight=obs_dist_weight,
            transition_nll_weight=transition_nll_weight,
        )
        history = model.fit(
            train_obs,
            train_latent,
            cf_observations=cf_train_obs,
            cf_latents=cf_train_latent,
            interventions=interventions,
        )
        result = evaluate_single_model(model, eval_obs, eval_latent, cf_eval_obs, interventions, seed=seed)
        result['final_train_loss'] = float(history['loss'][-1])
        result['final_cf_latent_loss'] = float(history['cf_latent'][-1])
        result['final_cf_obs_loss'] = float(history['cf_obs'][-1])
        result['final_int_dist_loss'] = float(history['int_dist'][-1])
        result['final_obs_dist_loss'] = float(history['obs_dist'][-1])
        result['final_transition_nll'] = float(history['transition_nll'][-1])
        summary['results'][latent_spec] = result

        spec_key = latent_spec.replace(',', '_')
        with open(paths.data / f'{dataset}_{spec_key}_results.json', 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        model.draw_samples(num_samples=len(eval_obs), seed=seed).to_csv(
            paths.samples / f'{dataset}_{spec_key}_obs_samples.csv', index=False
        )

        print(
            f"latent_mse={result['factual_latent_mse']:.6f} | "
            f"recon_mse={result['factual_recon_mse']:.6f} | "
            f"int_mmd_avg={result['interventional_mmd_avg']:.6f} | "
            f"int_rf_avg={result['interventional_rf_avg']:.6f} | "
            f"cf_mse_avg={result['counterfactual_obs_mse_avg']:.6f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run the mixed-curvature latent SCM benchmark.')
    parser.add_argument('--dataset', type=str, default='geo-chain-mixed')
    parser.add_argument('--num-samples', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden-dim', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--latent-specs', nargs='*', default=DEFAULT_SPECS)
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--recon-weight', type=float, default=0.75)
    parser.add_argument('--latent-weight', type=float, default=2.0)
    parser.add_argument('--structural-weight', type=float, default=1.0)
    parser.add_argument('--geometry-weight', type=float, default=0.2)
    parser.add_argument('--cf-latent-weight', type=float, default=1.0)
    parser.add_argument('--cf-obs-weight', type=float, default=2.0)
    parser.add_argument('--int-dist-weight', type=float, default=1.0)
    parser.add_argument('--obs-dist-weight', type=float, default=0.25)
    parser.add_argument('--transition-nll-weight', type=float, default=3.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_experiment(
        dataset=args.dataset,
        num_samples=args.num_samples,
        latent_specs=args.latent_specs,
        epochs=args.epochs,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        recon_weight=args.recon_weight,
        latent_weight=args.latent_weight,
        structural_weight=args.structural_weight,
        geometry_weight=args.geometry_weight,
        cf_latent_weight=args.cf_latent_weight,
        cf_obs_weight=args.cf_obs_weight,
        int_dist_weight=args.int_dist_weight,
        obs_dist_weight=args.obs_dist_weight,
        transition_nll_weight=args.transition_nll_weight,
    )


if __name__ == '__main__':
    main()
