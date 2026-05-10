from __future__ import annotations

import os
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import sympy
from dowhy import gcm

from utils.metrics import mmd, rf


def evaluate_model(
    model,
    n,
    factual_eval,
    cf_eval,
    dataset,
    model_name,
    r,
    samples_dir=None,
    images_dir=None,
    formula_gt=None,
    kan_params=None,
    verbose=False,
    intervention=None,
    num_classes=None,
    seed=None,
):
    del num_classes
    if intervention is None:
        intervention = [{"x1": lambda x: 1}]

    results = deepcopy(r)

    if seed is not None:
        np.random.seed(seed)

    if model_name in ["flow"]:
        obs_samples = model.draw_samples(num_samples=n)
    else:
        obs_samples = gcm.draw_samples(model, num_samples=n)

    obs_samples = obs_samples[factual_eval.columns]
    obs_samples.to_csv(os.path.join(samples_dir, f"{dataset}_obs_samples_n_{n}_{model_name}.csv"), index=False)

    results["mmd_obs_avg"] = mmd(factual_eval.to_numpy(), obs_samples.to_numpy())
    results["rf_acc_obs_avg"] = rf(factual_eval.to_numpy(), obs_samples.to_numpy())

    for node in factual_eval.columns:
        plt.hist([factual_eval[node], obs_samples[node]], label=["real", "sampled"], bins=20)
        plt.title(f"Node {node} distribution comparison")
        plt.legend(loc="best")
        plt.tight_layout()
        node_name = node.replace("/", "_")
        plt.savefig(os.path.join(images_dir, f"hist_{dataset}_eval_node_{node_name}_{n}_{model_name}.png"))
        plt.close()



    mmd_int = []
    rf_acc_int = []
    mse_cf = []
    mae_cf = []
    for inter_index, inter in enumerate(intervention):


        int_samples = int_samples[cf_eval[inter_index].columns]
        cf_estimates = cf_estimates[factual_eval.columns]

        int_samples.to_csv(os.path.join(samples_dir, f"{dataset}_int_samples_n_{n}_{model_name}_{inter_index}.csv"), index=False)
        cf_estimates.to_csv(os.path.join(samples_dir, f"{dataset}_cf_estimates_n_{n}_{model_name}_{inter_index}.csv"), index=False)

        mmd_int.append(mmd(cf_eval[inter_index].to_numpy(), int_samples.to_numpy()))
        rf_acc_int.append(rf(cf_eval[inter_index].to_numpy(), int_samples.to_numpy()))
        mse_cf.append(np.mean(np.square(cf_eval[inter_index].to_numpy() - cf_estimates.to_numpy())))
        mae_cf.append(np.mean(np.abs(cf_eval[inter_index].to_numpy() - cf_estimates.to_numpy())))

    results["mmd_int_avg"] = sum(mmd_int) / len(mmd_int)
    results["mmd_int_all"] = mmd_int
    results["rf_acc_int_avg"] = sum(rf_acc_int) / len(rf_acc_int)
    results["rf_acc_int_all"] = rf_acc_int
    results["mse_cf_avg"] = sum(mse_cf) / len(mse_cf)
    results["mse_cf_all"] = mse_cf
    results["mae_cf_avg"] = sum(mae_cf) / len(mae_cf)
    results["mae_cf_all"] = mae_cf
    return results

