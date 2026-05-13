import torch
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
import multiprocessing

from Kernels import gaussian_kernel, laplace_kernel
from Neural_Network_Models import NN_1
from utils import datagenerate, train_model, conditional_mean, conditional_sd

# ---------------------------------------------------------------------------
# Kernel selection — comment/uncomment to choose which kernels to run
# ---------------------------------------------------------------------------
def linear_kernel(A, B, sigma=None):
    return A @ B.T

def quadratic_kernel(A, B, sigma=None):
    return (A @ B.T + 1.0) ** 2

KERNELS = {
    "gaussian":  gaussian_kernel,
    # "laplace":   laplace_kernel,
    # "linear":    linear_kernel,
    # "quadratic": quadratic_kernel,
}

# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def sample_model_conditional(model, X, eta_dim, n_samples=1000):
    eta   = torch.randn(n_samples, eta_dim)
    X_rep = X.expand(n_samples, -1)
    inp   = torch.cat([X_rep, eta], dim=1)
    with torch.no_grad():
        return model(inp).squeeze().cpu().numpy()


def mean_sd_mse(model, simulation_setting, X, eta_dim, n_samples=1000):
    true_mean = conditional_mean(simulation_setting, X).item()
    true_sd   = conditional_sd(simulation_setting, X).item()
    y_model   = sample_model_conditional(model, X, eta_dim, n_samples=n_samples)
    mse_mean  = (np.mean(y_model) - true_mean) ** 2
    mse_sd    = (np.std(y_model)  - true_sd)   ** 2
    return mse_mean, mse_sd


def train_once(simulation_setting, kernel, bandwidth, neighbors,
               X_dim=5, eta_dim=5, n_train=5000, n_val=500, epochs=1000):
    torch.manual_seed(2026)
    X_train = torch.randn(n_train, X_dim)
    Y_train = datagenerate(simulation_setting, X_train)
    X_val   = torch.randn(n_val, X_dim)
    Y_val   = datagenerate(simulation_setting, X_val)

    model     = NN_1(input_size=X_dim + eta_dim, hidden_size=50, output_size=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

    model = train_model(
        initial_model=model,
        n_samp_train=n_train,
        X_dimension=X_dim,
        data_X=X_train,
        data_Y=Y_train,
        eta_dimension=eta_dim,
        n_samp_validation=n_val,
        validation_data_X=X_val,
        validation_data_Y=Y_val,
        kernel=kernel,
        kernel_bandwidth=bandwidth,
        num_neighbors=neighbors,
        batch_size=250,
        optimizer=optimizer,
        epochs=epochs,
        checkpoint_interval=epochs,
    )
    return model

# ---------------------------------------------------------------------------
# Single grid-point worker  (runs in its own process)
# ---------------------------------------------------------------------------

def _run_grid_point(simulation_setting, kernel, bandwidth, neighbors,
                    n_eval_points, seed_offset):
    """Train one model and evaluate MSE for a single (bandwidth, neighbors) pair."""
    # Unique seed per worker so data is not identical across all runs
    torch.manual_seed(2026 + seed_offset)
    np.random.seed(2026 + seed_offset)

    model = train_once(simulation_setting, kernel, bandwidth, neighbors)

    X_test_points = torch.zeros(n_eval_points, 5)
    mse_means, mse_sds = [], []
    for x in X_test_points:
        mm, ms = mean_sd_mse(model, simulation_setting, x.unsqueeze(0), eta_dim=5)
        mse_means.append(mm)
        mse_sds.append(ms)

    return bandwidth, neighbors, np.mean(mse_means), np.mean(mse_sds)

# ---------------------------------------------------------------------------
# Ablation — fully parallel over the (bandwidth × neighbors) grid
# ---------------------------------------------------------------------------

def run_ablation(
    simulation_setting="Setting 1",
    bandwidth_list=None,
    neighbor_list=None,
    kernels_dict=None,
    n_eval_points=25,
    n_jobs=-1,
):
    if bandwidth_list is None:
        bandwidth_list = np.logspace(-2.5, 0, 10).tolist()
    if neighbor_list is None:
        neighbor_list = [5, 10, 15, 20, 25, 30, 35, 40]
    if kernels_dict is None:
        kernels_dict = KERNELS

    n_cores = multiprocessing.cpu_count() if n_jobs == -1 else n_jobs
    grid    = [(bw, nn) for bw in bandwidth_list for nn in neighbor_list]
    print(f"Grid size: {len(grid)} jobs  |  cores available: {n_cores}")

    tables_mean = {}
    tables_sd   = {}

    n_kernels = len(kernels_dict)
    for k_idx, (kname, kernel) in enumerate(kernels_dict.items(), 1):
        print(f"\n[{k_idx}/{n_kernels}] Kernel: {kname} — launching {len(grid)} parallel jobs …")

        # Enumerate grid so each worker gets a distinct seed offset
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_grid_point)(
                simulation_setting, kernel, bw, nn, n_eval_points, idx
            )
            for idx, (bw, nn) in enumerate(
                tqdm(grid, desc=f"  {kname}", unit="job")
            )
        )

        # Re-assemble into (bandwidth × neighbors) tables
        bw_labels = [f"{b:.4f}" for b in bandwidth_list]
        mse_mean_grid = pd.DataFrame(index=bw_labels, columns=neighbor_list, dtype=float)
        mse_sd_grid   = pd.DataFrame(index=bw_labels, columns=neighbor_list, dtype=float)

        for bw, nn, mm, ms in results:
            bw_label = f"{bw:.4f}"
            mse_mean_grid.loc[bw_label, nn] = mm
            mse_sd_grid.loc[bw_label, nn]   = ms

        mse_mean_grid.index.name   = "bandwidth"
        mse_mean_grid.columns.name = "neighbors"
        mse_sd_grid.index.name     = "bandwidth"
        mse_sd_grid.columns.name   = "neighbors"

        tables_mean[kname] = mse_mean_grid
        tables_sd[kname]   = mse_sd_grid

    return tables_mean, tables_sd

# ---------------------------------------------------------------------------
# Table display / save
# ---------------------------------------------------------------------------

def print_tables(tables_mean, tables_sd):
    for kname in tables_mean:
        print(f"\n{'='*60}")
        print(f"Kernel: {kname}")
        print(f"{'='*60}")
        print("\n--- MSE (conditional mean) ---")
        print(tables_mean[kname].to_string(float_format="{:.4f}".format))
        print("\n--- MSE (conditional SD) ---")
        print(tables_sd[kname].to_string(float_format="{:.4f}".format))


def save_tables(tables_mean, tables_sd, save_dir="."):
    import os
    os.makedirs(save_dir, exist_ok=True)
    for kname in tables_mean:
        path_mean = os.path.join(save_dir, f"{kname}_mse_mean.csv")
        path_sd   = os.path.join(save_dir, f"{kname}_mse_sd.csv")
        tables_mean[kname].to_csv(path_mean)
        tables_sd[kname].to_csv(path_sd)
        print(f"Saved: {path_mean}")
        print(f"Saved: {path_sd}")
