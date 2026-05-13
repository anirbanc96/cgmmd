"""
plot.py — read results.csv and produce two plots:
  1. Conditional mean MSE vs d_raw  (plot_mean_mse.pdf)
  2. Conditional SD   MSE vs d_raw  (plot_sd_mse.pdf)

Each unique (kernel, num_neighbors, kernel_bandwidth) combination becomes one
curve per z_fixed_val panel. Shaded band = mean ± 1 SD across repeats.

Edit LEGEND_NAMES to customise curve labels.
Keys are (kernel, num_neighbors, kernel_bandwidth) tuples.

Run with:
    python plot.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

# =============================================================================
#  CUSTOMISE LEGEND NAMES HERE
#  Keys: (kernel, num_neighbors, kernel_bandwidth)
#  Values: string label shown in the legend
# =============================================================================

LEGEND_NAMES: dict[tuple, str] = {
    ("gaussian", 25, 0.5): "Gaussian",
    ("laplace",  25, 0.5): "Laplace",
    ("imq",      25, 0.5): "IMQ",
}

# =============================================================================
#  PLOT SETTINGS
# =============================================================================

RESULTS_FILE    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.csv")
OUTPUT_MEAN_MSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_mean_mse.pdf")
OUTPUT_SD_MSE   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_sd_mse.pdf")

FIGSIZE_PER_PANEL = (3, 3)
LINEWIDTH  = 1.8
ALPHA_BAND = 0.15
DPI        = 1200

# =============================================================================


def _auto_label(kernel: str, num_neighbors: int, kernel_bandwidth: float) -> str:
    return f"{kernel}, k={num_neighbors}, bw={kernel_bandwidth}"


def _make_figure(
    df: pd.DataFrame,
    mean_col: str,
    sd_col: str,
    ylabel: str,
    title: str,
    output_file: str,
) -> None:
    z_vals     = sorted(df["z_fixed_val"].unique())
    conditions = (
        df[["kernel", "num_neighbors", "kernel_bandwidth"]]
        .drop_duplicates()
        .sort_values(["kernel", "num_neighbors", "kernel_bandwidth"])
    )

    kernels    = sorted(df["kernel"].unique())
    bandwidths = sorted(df["kernel_bandwidth"].unique())
    neighbors  = sorted(df["num_neighbors"].unique())

    color_map  = {k: c for k, c in zip(kernels,   cm.tab10(np.linspace(0, 0.6, len(kernels))))}
    ls_map     = {bw: ls for bw, ls in zip(bandwidths, ["-", "--", "-.", ":"])}
    marker_map = {nb: m  for nb, m  in zip(neighbors,  ["o", "s", "^", "D", "v"])}

    n_panels = len(z_vals)
    fig_w    = FIGSIZE_PER_PANEL[0] * n_panels
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, FIGSIZE_PER_PANEL[1]), squeeze=False)

    for col_idx, zval in enumerate(z_vals):
        ax  = axes[0][col_idx]
        sub = df[df["z_fixed_val"] == zval]

        for _, cond in conditions.iterrows():
            kernel, num_neighbors, kernel_bandwidth = (
                cond["kernel"], cond["num_neighbors"], cond["kernel_bandwidth"]
            )
            grp = sub[
                (sub["kernel"]           == kernel) &
                (sub["num_neighbors"]    == num_neighbors) &
                (sub["kernel_bandwidth"] == kernel_bandwidth)
            ].sort_values("d_raw")

            x    = grp["d_raw"].values
            mean = grp[mean_col].values
            sd   = grp[sd_col].fillna(0).values/5

            color  = color_map[kernel]
            ls     = ls_map.get(kernel_bandwidth, "-")
            marker = marker_map.get(num_neighbors, "o")
            label  = LEGEND_NAMES.get(
                (kernel, int(num_neighbors), float(kernel_bandwidth)),
                _auto_label(kernel, num_neighbors, kernel_bandwidth),
            )

            ax.plot(x, mean, color=color, linestyle=ls, marker=marker,
                    linewidth=LINEWIDTH, label=label, markersize=4)
            ax.fill_between(x, mean - sd, mean + sd,
                            color=color, alpha=ALPHA_BAND)
            ax.set_ylim(0, 0.1)

        # ax.set_title(f"z = {zval:+g}", fontsize=11)
        # ax.set_title(ylabel, fontsize = 15)
        ax.set_xlabel("$d$", fontsize=15)
        # if col_idx == 0:
            # ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        ax.legend(fontsize=12, loc="best", framealpha=0.9)

    fig.suptitle(ylabel, fontsize=20, y=1)
    fig.tight_layout()
    fig.savefig(output_file, dpi=DPI, bbox_inches="tight")
    print(f"Plot saved → {output_file}")
    plt.close(fig)


def plot(
    results_file: str = RESULTS_FILE,
    output_mean_mse: str = OUTPUT_MEAN_MSE,
    output_sd_mse: str = OUTPUT_SD_MSE,
) -> None:
    df = pd.read_csv(results_file)

    _make_figure(
        df,
        mean_col    = "mean_mse_mean",
        sd_col      = "mean_mse_sd",
        ylabel      = "Conditional mean MSE",
        # title       = "Conditional Mean MSE vs Ambient Dimension",
        title = None,
        output_file = output_mean_mse,
    )

    _make_figure(
        df,
        mean_col    = "sd_mse_mean",
        sd_col      = "sd_mse_sd",
        ylabel      = "Conditional SD MSE",
        # title       = "Conditional SD MSE vs Ambient Dimension",
        title = None,
        output_file = output_sd_mse,
    )


if __name__ == "__main__":
    plot()
