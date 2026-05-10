import numpy as np
import pandas as pd
import networkx as nx


class graph_data(object):
    def __init__(self, name="3-chain-linear"):
        self.name = name

    def standardize(self, x):
        mean_x = np.mean(x)
        std_x = np.std(x)
        x_std = (x - mean_x) / std_x
        return x_std, mean_x, std_x

    def generate(self, num_samples=100, seed=None, discrete=False, alpha=None, return_u=False):
        del alpha, return_u
        if seed is not None:
            np.random.seed(seed)

        if self.name != "3-chain-linear":
            raise ValueError(f"{self.name}")

        u1 = np.random.normal(0, 1, num_samples)
        u2 = np.random.normal(0, 1, num_samples)
        u3 = np.random.normal(0, 1, num_samples)
        x1 = u1
        x2 = 10 * x1 - u2
        x2, mean_x2, std_x2 = self.standardize(x2)
        x3 = 0.25 * x2 + 2 * u3
        x3, mean_x3, std_x3 = self.standardize(x3)
        if discrete:
            raise ValueError("")

        def cf_x1_3chainlinear(x1_val):
            x1_cf = x1_val * np.ones_like(x1)
            x2_cf = 10 * x1_cf - u2
            x2_cf = (x2_cf - mean_x2) / std_x2
            x3_cf = 0.25 * x2_cf + 2 * u3
            x3_cf = (x3_cf - mean_x3) / std_x3
            return np.vstack([x1_cf, x2_cf, x3_cf]).T

        def cf_x2_3chainlinear(x2_val):
            x1_cf = u1
            x2_cf = x2_val * np.ones_like(x2)
            x3_cf = 0.25 * x2_cf + 2 * u3
            x3_cf = (x3_cf - mean_x3) / std_x3
            return np.vstack([x1_cf, x2_cf, x3_cf]).T

        var_names = ["x1", "x2", "x3"]
        graph = nx.DiGraph([("x1", "x2"), ("x2", "x3")])
        data = pd.DataFrame(np.vstack([x1, x2, x3]).T, columns=var_names)
        cfs = [
            cf_x1_3chainlinear(-1),
            cf_x1_3chainlinear(0),
            cf_x1_3chainlinear(1),
            cf_x2_3chainlinear(-1),
            cf_x2_3chainlinear(0),
            cf_x2_3chainlinear(1),
        ]
        data_cf = [pd.DataFrame(c, columns=var_names) for c in cfs]
        formula = {
            "x2": lambda x1: (10 * x1 - mean_x2) / std_x2,
            "x3": lambda x2: (0.25 * x2 - mean_x3) / std_x3,
            "x2_str": f"(10 * x1 - {mean_x2})/{std_x2}",
            "x3_str": f"(0.25 * x2 - {mean_x3})/{std_x3}",
        }
        return data, data_cf, graph, formula
