import argparse
import os
import numpy as np

from Kernels import gaussian_kernel, laplace_kernel
from ablation_mse_parallel import run_ablation, print_tables, save_tables

# ---------------------------------------------------------------------------
# Full kernel set
# ---------------------------------------------------------------------------

ALL_KERNELS = {
    "gaussian":  gaussian_kernel,
    "laplace":   laplace_kernel,
}

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ablation MSE — Midway3 entry point (one kernel per SLURM array task)."
    )
    parser.add_argument(
        "--kernel", type=str, default=None,
        choices=list(ALL_KERNELS),
        help="Kernel to run. If omitted, all kernels are run sequentially.",
    )
    parser.add_argument(
        "--out-dir", type=str, default="results",
        help="Directory to write CSV results (default: results/).",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=-1,
        help="Parallel workers (-1 = all cores on the node).",
    )
    args = parser.parse_args()

    kernels_to_run = (
        {args.kernel: ALL_KERNELS[args.kernel]}
        if args.kernel is not None
        else ALL_KERNELS
    )

    print(f"Kernel(s): {list(kernels_to_run)}  |  out-dir: {args.out_dir}  |  n-jobs: {args.n_jobs}")

    tables_mean, tables_sd = run_ablation(
        simulation_setting="Setting 1",
        bandwidth_list=np.logspace(-4, 2, 10).tolist(),
        neighbor_list=[5, 15, 30, 45, 60, 75, 90],
        kernels_dict=kernels_to_run,
        n_eval_points=100,
        n_jobs=args.n_jobs,
    )

    print_tables(tables_mean, tables_sd)
    save_tables(tables_mean, tables_sd, save_dir=args.out_dir)
