"""
STATIC PHOSPHORUS MODEL
Visualisation of steady-state concentration distributions.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from pathlib import Path


def show_static(
    source_counts,
    output_dir,
    figure_size=None,
    colormap="viridis",
    save_figure=False,
    output_file="static_concentration.png",
    show=True,
):
    """
    Display steady-state phosphorus concentration distributions.

    Parameters
    ----------
    source_counts : list or tuple of int
        Source configurations to display (1, 2 and/or 3).

    output_dir : str or Path
        Directory containing the static_N*.npz files.

    figure_size : tuple, optional
        Figure dimensions. Automatically determined if None.

    colormap : str, optional
        Matplotlib colormap.

    save_figure : bool, optional
        Whether to export the figure as a PNG.

    output_file : str, optional
        PNG filename when saving is enabled.

    show : bool, optional
        Whether to display the plot
    """

    # --------------------------------------------------------
    # 1. VALIDATE INPUT
    # --------------------------------------------------------

    if not source_counts:
        raise ValueError("At least one source configuration is required.")

    if any(N not in (1, 2, 3) for N in source_counts):
        raise ValueError("Source counts must be 1, 2 or 3.")

    source_counts = list(dict.fromkeys(source_counts))

    output_dir = Path(output_dir)

    if not output_dir.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {output_dir}")

    # --------------------------------------------------------
    # 2. LOAD DATA
    # --------------------------------------------------------

    data = []

    for N in source_counts:
        filename = output_dir / f"static_N{N}.npz"

        if not filename.is_file():
            raise FileNotFoundError(
                f"Could not find {filename}. "
                "Run the corresponding static simulation first."
            )

        with np.load(filename) as simulation:
            data.append({key: simulation[key].copy() for key in simulation.files})

    global_max = max(np.max(d["concentration"]) for d in data)

    global_min = min(np.min(d["concentration"][d["concentration"] > 0]) for d in data)

    # --------------------------------------------------------
    # 3. FIGURE SETUP
    # --------------------------------------------------------

    n_plots = len(source_counts)

    if figure_size is None:
        figure_size = (6 * n_plots, 6)

    fig, axes = plt.subplots(
        1,
        n_plots,
        figsize=figure_size,
        constrained_layout=True,
        squeeze=False,
    )

    axes = axes.ravel()

    # --------------------------------------------------------
    # 4. PLOT CONCENTRATION DISTRIBUTIONS
    # --------------------------------------------------------

    for ax, simulation, N in zip(axes, data, source_counts):
        x = simulation["cell_x"]
        y = simulation["cell_y"]
        C = simulation["concentration"]
        sources = simulation["source_positions"]

        plot = ax.scatter(
            x,
            y,
            c=C,
            cmap=colormap,
            norm=LogNorm(
                vmin=global_min,
                vmax=global_max,
            ),
            s=5,
            marker="s",
            linewidths=0,
        )

        ax.scatter(
            sources[:, 0],
            sources[:, 1],
            color="red",
            marker="x",
            s=80,
            linewidths=2,
            label="Pollution sources",
            zorder=3,
        )

        radius = float(simulation["lake_radius"])

        circle = plt.Circle(
            (0, 0),
            radius,
            fill=False,
            color="black",
            linewidth=1.2,
        )

        ax.add_patch(circle)

        ax.set_title(
            f"N = {N} pollution source(s)",
            fontsize=13,
        )

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")

        ax.set_xlim(-radius * 1.05, radius * 1.05)
        ax.set_ylim(-radius * 1.05, radius * 1.05)

        ax.legend(loc="upper right", fontsize=8)

    # --------------------------------------------------------
    # 5. SHARED COLOUR BAR
    # --------------------------------------------------------

    cbar = fig.colorbar(
        plot,
        ax=axes.tolist(),
        shrink=0.85,
        pad=0.02,
    )

    cbar.set_label(
        r"Phosphorus concentration (g/m$^3$)",
        fontsize=12,
    )

    fig.suptitle(
        "Steady-State Phosphorus Concentration",
        fontsize=16,
    )

    # --------------------------------------------------------
    # 6. SAVE AND DISPLAY
    # --------------------------------------------------------

    if save_figure:
        png_path = output_dir / output_file

        fig.savefig(
            png_path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"Saved figure: {png_path}")

    if show:
        plt.show()

    plt.close(fig)
