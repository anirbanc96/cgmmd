"""
runner.py — hyperparameter grid and experiment orchestration.

Edit HYPERPARAMS below to configure the sweep.
Results are saved to results.csv in this folder.

Run with:
    python runner.py
"""

import sys
import os
import importlib.util
import itertools

# ── mp spawn fix ──────────────────────────────────────────────────────────────
if not hasattr(sys.modules["__main__"], "__spec__") or sys.modules["__main__"].__spec__ is None:
    try:
        main_path = sys.argv[0] if (len(sys.argv) > 0 and sys.argv[0]) else os.path.abspath(__file__)
        sys.modules["__main__"].__spec__ = importlib.util.spec_from_file_location("__main__", main_path)
    except Exception:
        class _DummySpec:
            origin = None
            submodule_search_locations = None
        sys.modules["__main__"].__spec__ = _DummySpec()
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import torch.multiprocessing as mp
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment import run_single_experiment, INTRINSIC_DIMS


# =============================================================================
#  HYPERPARAMETERS — edit here
# =============================================================================

HYPERPARAMS = dict(
    simulation_setting = "Setting 9",

    # --- sweep dimensions: each list entry produces a separate set of curves ---
    kernels            = ["gaussian", "laplace", "imq"],
    z_fixed_vals       = [0.5, -0.5],
    num_neighbors      = [25],
    kernel_bandwidths  = [0.5],

    # --- fixed training parameters ---
    global_seed        = 42,
    eta_dimension      = 5,
    n_samp_train       = 1000,
    n_samp_validation  = 200,
    n_samp_eval_dist   = 200,
    learning_rate      = 5e-4,
    lr_step_size       = 1000,
    epochs             = 500,
    gamma              = 0.5,
    hidden_size        = 50,
    batch_size         = 250,
    n_repeats          = 25,
)

# =============================================================================


def _d_raw_grid(d_int: int) -> list[int]:
    """Ambient-dimension grid: d_int + fixed offsets."""
    offsets = [20, 45, 95, 195, 295, 395, 495]
    return sorted(set(d_int + o for o in offsets))


def _aggregate(raw_results: list[dict], z_fixed_vals: list) -> pd.DataFrame:
    """
    For each (kernel, num_neighbors, kernel_bandwidth, z_fixed_val, d_raw),
    compute mean and SD (across repeats) of conditional mean MSE and SD MSE.
    """
    raw_df = pd.DataFrame(raw_results)
    group_keys = ["kernel", "num_neighbors", "kernel_bandwidth", "d_raw"]
    rows = []
    for keys, grp in raw_df.groupby(group_keys):
        kernel, num_neighbors, kernel_bandwidth, d_raw = keys
        for zval in z_fixed_vals:
            mean_col = f"mean_mse_z{zval}"
            sd_col   = f"sd_mse_z{zval}"
            rows.append({
                "kernel":           kernel,
                "num_neighbors":    num_neighbors,
                "kernel_bandwidth": kernel_bandwidth,
                "z_fixed_val":      zval,
                "d_raw":            d_raw,
                "mean_mse_mean":    grp[mean_col].mean(),
                "mean_mse_sd":      grp[mean_col].std(ddof=1),
                "sd_mse_mean":      grp[sd_col].mean(),
                "sd_mse_sd":        grp[sd_col].std(ddof=1),
            })
    return (
        pd.DataFrame(rows)
        .sort_values(["kernel", "num_neighbors", "kernel_bandwidth", "z_fixed_val", "d_raw"])
        .reset_index(drop=True)
    )


def run():
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    ctx = mp.get_context("spawn")

    hp = HYPERPARAMS
    simulation_setting = hp["simulation_setting"]
    d_int      = INTRINSIC_DIMS[simulation_setting]
    d_raw_grid = _d_raw_grid(d_int)
    n_repeats  = hp["n_repeats"]

    conditions = list(itertools.product(
        hp["kernels"],
        hp["num_neighbors"],
        hp["kernel_bandwidths"],
    ))

    print("─" * 60)
    print("  Manifold Dimension Ablation Study")
    print("─" * 60)
    print(f"  Setting          : {simulation_setting}")
    print(f"  d_int            : {d_int}  (fixed)")
    print(f"  d_raw grid       : {d_raw_grid}")
    print(f"  Kernels          : {hp['kernels']}")
    print(f"  z_fixed_vals     : {hp['z_fixed_vals']}")
    print(f"  num_neighbors    : {hp['num_neighbors']}")
    print(f"  kernel_bandwidths: {hp['kernel_bandwidths']}")
    print(f"  Repeats          : {n_repeats}")
    print(f"  Conditions       : {len(conditions)}")
    print(f"  Global seed      : {hp['global_seed']}")
    print()

    # Build task list (order determines seed assignment)
    task_tuples = [
        (kernel_name, num_neighbors, kernel_bandwidth, d_raw, rep)
        for kernel_name, num_neighbors, kernel_bandwidth in conditions
        for d_raw in d_raw_grid
        for rep in range(n_repeats)
    ]

    # Derive one independent seed per task from the global seed
    ss = np.random.SeedSequence(hp["global_seed"])
    task_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(len(task_tuples))]

    task_args = [
        (
            d_raw,
            simulation_setting,
            d_int,
            kernel_name,
            num_neighbors,
            kernel_bandwidth,
            hp["z_fixed_vals"],
            hp["eta_dimension"],
            hp["n_samp_train"],
            hp["n_samp_validation"],
            hp["n_samp_eval_dist"],
            hp["learning_rate"],
            hp["lr_step_size"],
            hp["epochs"],
            hp["gamma"],
            hp["hidden_size"],
            hp["batch_size"],
            rep,
            seed,
        )
        for (kernel_name, num_neighbors, kernel_bandwidth, d_raw, rep), seed
        in zip(task_tuples, task_seeds)
    ]

    total = len(task_args)
    print(f"Launching {total} tasks "
          f"({len(conditions)} conditions × {len(d_raw_grid)} d_raw × {n_repeats} repeats) …\n")

    num_procs = min(total, os.cpu_count() or 1)
    with ctx.Pool(processes=num_procs) as pool:
        raw_results = pool.starmap(run_single_experiment, task_args)

    df = _aggregate(raw_results, hp["z_fixed_vals"])

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nResults saved → {out_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run()
