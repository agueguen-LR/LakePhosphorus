"""
DYNAMIC PHOSPHORUS MODEL
Animation of time-dependent concentration distributions.

Loads:
    dynamic_N1.npz (or any selected dynamic NPZ file)

Displays:
    Animated phosphorus concentration over the simulation period.

Examples:
    python dynamic_plot.py dynamic_results/dynamic_N1.npz

    python dynamic_plot.py dynamic_results/dynamic_N3.npz --interval 100

    python dynamic_plot.py dynamic_results/dynamic_N2.npz --skip 5

    python dynamic_plot.py dynamic_results/dynamic_N1.npz \
        --save animation.gif
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import LogNorm
from matplotlib.animation import FuncAnimation, PillowWriter


# ============================================================
# 1. ANIMATION SETTINGS
# ============================================================

COLORMAP = "viridis"

FIGURE_SIZE = (9, 8)

# Default playback interval between displayed frames (ms)
INTERVAL = 100

# Default number of simulation snapshots skipped
FRAME_SKIP = 1

# Animation export settings
FPS = 15


# ============================================================
# 2. LOAD SIMULATION DATA
# ============================================================


def load_simulation(filename):
    """
    Load dynamic simulation results from an NPZ file.
    """

    filename = Path(filename)

    if not filename.is_file():
        raise FileNotFoundError(f"Simulation file not found: {filename}")

    with np.load(filename) as data:
        required = [
            "cell_x",
            "cell_y",
            "concentration_snapshots",
            "snapshot_times_days",
            "source_positions",
            "lake_radius",
        ]

        missing = [key for key in required if key not in data]

        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        simulation = {key: data[key].copy() for key in required}

    # Validate dimensions
    snapshots = simulation["concentration_snapshots"]

    if snapshots.ndim != 2:
        raise ValueError(
            "Concentration snapshots must have shape (n_snapshots, n_cells)."
        )

    if snapshots.shape[1] != len(simulation["cell_x"]):
        raise ValueError("Snapshot dimensions do not match mesh dimensions.")

    if len(simulation["snapshot_times_days"]) != len(snapshots):
        raise ValueError("Snapshot times do not match the number of snapshots.")

    if not np.all(np.isfinite(snapshots)):
        raise ValueError("Concentration snapshots contain invalid values.")

    if np.any(snapshots < 0):
        raise ValueError("Concentration snapshots contain negative values.")

    return simulation


# ============================================================
# 3. CREATE ANIMATION
# ============================================================


def animate_dynamic(
    filename,
    interval=INTERVAL,
    frame_skip=FRAME_SKIP,
    save_file=None,
):
    """
    Animate the phosphorus concentration evolution.

    Parameters
    ----------
    filename : str or Path
        Dynamic simulation NPZ file.

    interval : int
        Time between animation frames in milliseconds.

    frame_skip : int
        Number of simulation snapshots skipped between
        displayed frames. 1 displays every snapshot.

    save_file : str or Path, optional
        Export animation as GIF or MP4.
    """

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    simulation = load_simulation(filename)

    x = simulation["cell_x"]
    y = simulation["cell_y"]

    snapshots = simulation["concentration_snapshots"]
    times = simulation["snapshot_times_days"]

    sources = simulation["source_positions"]
    radius = float(simulation["lake_radius"])

    n_snapshots = len(snapshots)

    if frame_skip < 1:
        raise ValueError("Frame skip must be at least 1.")

    frame_indices = np.arange(
        0,
        n_snapshots,
        frame_skip,
    )

    if frame_indices[-1] != n_snapshots - 1:
        frame_indices = np.append(
            frame_indices,
            n_snapshots - 1,
        )

    # --------------------------------------------------------
    # COLOUR SCALE
    # --------------------------------------------------------

    positive_values = snapshots[snapshots > 0]

    if len(positive_values) == 0:
        raise ValueError("No positive concentrations available.")

    vmin = np.min(positive_values)
    vmax = np.max(positive_values)

    if vmin == vmax:
        vmin *= 0.1
        vmax *= 10.0

    norm = LogNorm(
        vmin=vmin,
        vmax=vmax,
    )

    # --------------------------------------------------------
    # FIGURE SETUP
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        constrained_layout=True,
    )

    initial_concentration = np.maximum(
        snapshots[0],
        vmin,
    )

    plot = ax.scatter(
        x,
        y,
        c=initial_concentration,
        cmap=COLORMAP,
        norm=norm,
        s=5,
        marker="s",
        linewidths=0,
    )

    # Pollution sources
    ax.scatter(
        sources[:, 0],
        sources[:, 1],
        color="red",
        marker="x",
        s=100,
        linewidths=2,
        label="Pollution sources",
        zorder=3,
    )

    # Lake boundary
    circle = plt.Circle(
        (0, 0),
        radius,
        fill=False,
        color="black",
        linewidth=1.5,
    )

    ax.add_patch(circle)

    ax.set_aspect("equal")

    ax.set_xlim(-radius * 1.05, radius * 1.05)
    ax.set_ylim(-radius * 1.05, radius * 1.05)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    ax.legend(loc="upper right")

    # --------------------------------------------------------
    # COLOUR BAR
    # --------------------------------------------------------

    cbar = fig.colorbar(
        plot,
        ax=ax,
        shrink=0.85,
        pad=0.03,
    )

    cbar.set_label(
        r"Phosphorus concentration (g/m$^3$)",
        fontsize=12,
    )

    # --------------------------------------------------------
    # TIME DISPLAY
    # --------------------------------------------------------

    N = len(sources)

    time_text = ax.set_title(
        f"Dynamic phosphorus concentration | N = {N}\nDay {times[0]:.2f}",
        fontsize=14,
    )

    # --------------------------------------------------------
    # ANIMATION UPDATE FUNCTION
    # --------------------------------------------------------

    def update(frame_number):

        index = frame_indices[frame_number]

        concentration = np.maximum(
            snapshots[index],
            vmin,
        )

        plot.set_array(concentration)

        time_text.set_text(
            f"Dynamic phosphorus concentration | N = {N}\n"
            f"Day {times[index]:.2f} / {times[-1]:.2f}"
        )

        return plot, time_text

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=interval,
        blit=False,
        repeat=True,
    )

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    if save_file is not None:
        save_file = Path(save_file)

        if save_file.suffix.lower() == ".gif":
            print("Exporting GIF...")

            animation.save(
                save_file,
                writer=PillowWriter(fps=FPS),
            )

        elif save_file.suffix.lower() == ".mp4":
            print("Exporting MP4...")

            animation.save(
                save_file,
                writer="ffmpeg",
                fps=FPS,
            )

        else:
            raise ValueError("Animation format must be .gif or .mp4.")

        print(f"Saved animation: {save_file}")

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print("\n========================================")
    print(" DYNAMIC ANIMATION")
    print("========================================")

    print(f"Input file: {filename}")
    print(f"Source count: {N}")
    print(f"Number of snapshots: {n_snapshots}")
    print(f"Displayed frames: {len(frame_indices)}")
    print(f"Simulation duration: {times[-1]:.2f} days")
    print(f"Playback interval: {interval} ms")

    plt.show()

    return animation


# ============================================================
# 4. COMMAND-LINE INTERFACE
# ============================================================


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Animate phosphorus concentration evolution from a dynamic FVM simulation."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:

  python dynamic_plot.py dynamic_results/dynamic_N1.npz
      Animate the N=1 simulation.

  python dynamic_plot.py dynamic_results/dynamic_N3.npz \
      --interval 50
      Play the animation faster.

  python dynamic_plot.py dynamic_results/dynamic_N2.npz \
      --skip 5
      Display every fifth snapshot.

  python dynamic_plot.py dynamic_results/dynamic_N1.npz \
      --save animation.gif
      Display and export as GIF.

  python dynamic_plot.py dynamic_results/dynamic_N3.npz \
      --save animation.mp4
      Display and export as MP4.

Controls:
  Matplotlib animation controls allow playback,
  pausing and navigating through the animation.
        """,
    )

    parser.add_argument(
        "file", type=Path, help="Path to the dynamic simulation NPZ file."
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=INTERVAL,
        help="Playback interval in milliseconds (default: 100).",
    )

    parser.add_argument(
        "--skip",
        type=int,
        default=FRAME_SKIP,
        help="Number of snapshots skipped between frames (default: 1).",
    )

    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        metavar="FILE",
        help="Optional animation export (.gif or .mp4).",
    )

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    return parser.parse_args()


# ============================================================
# 5. MAIN EXECUTION
# ============================================================


def main():

    args = parse_arguments()

    if args.interval <= 0:
        raise ValueError("Animation interval must be positive.")

    animate_dynamic(
        filename=args.file,
        interval=args.interval,
        frame_skip=args.skip,
        save_file=args.save,
    )


if __name__ == "__main__":
    main()
