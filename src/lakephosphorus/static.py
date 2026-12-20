"""
STATIC PHOSPHORUS TRANSPORT MODEL
Finite Volume Method (FVM)

Solves the steady-state 2D advection-diffusion-adsorption
equation for N = 1, 2, 3 pollution sources.

          div(Dgrad(C)) - div(uC) - kC + S = 0

Output:
    static_N1.npz
    static_N2.npz
    static_N3.npz

Each file contains the concentration field, mesh geometry,
face connectivity, source distribution and velocity field.
These arrays are designed for reuse in the dynamic FVM solver.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
import argparse
import sys
from pathlib import Path

from lakephosphorus import show_static


# ============================================================
# 1. MODEL PARAMETERS
# ============================================================

# Lake geometry
LAKE_AREA = 2.0e6  # m^2
LAKE_DEPTH = 2.0  # m
LAKE_RADIUS = np.sqrt(LAKE_AREA / np.pi)

# Pollution sources
C_IN = 0.05  # g/m^3
Q_TOTAL = 3.0e-3  # m^3/s
SIGMA = 5.0  # m
SOURCE_COUNTS = (1, 2, 3)
SOURCE_ANGLE = np.deg2rad(30)  # radians
SHORELINE_FACTOR = 2.0  # Gaussian shoreline correction

# Transport parameters
DIFFUSION = 0.1  # m^2/s
ADSORPTION = 5.8e-7  # s^-1
VELOCITY_MAGNITUDE = 1e-4  # m/s

# Numerical parameters
DX_TARGET = 5.0  # m, target cell width

# Dynamic simulation parameters (stored for later use)
TIME_STEP = 600.0  # s
SIMULATION_DAYS = 50
SIMULATION_TIME = SIMULATION_DAYS * 86400.0

# Output
OUTPUT_PREFIX = "static"


# ============================================================
# 2. MESH GENERATION
# ============================================================


def create_mesh():
    """
    Create a Cartesian cell-centred mesh inside a circular lake.

    Cells are retained if their centres lie inside the lake.

    Returns:
        Mesh dictionary containing cell geometry and
        internal face connectivity.
    """

    n = int(np.ceil(2.0 * LAKE_RADIUS / DX_TARGET))

    dx = 2.0 * LAKE_RADIUS / n
    dy = dx

    x = np.linspace(-LAKE_RADIUS + dx / 2, LAKE_RADIUS - dx / 2, n)

    y = np.linspace(-LAKE_RADIUS + dy / 2, LAKE_RADIUS - dy / 2, n)

    X, Y = np.meshgrid(x, y)

    # Circular domain
    inside = X**2 + Y**2 <= LAKE_RADIUS**2

    # Map grid locations to consecutive cell indices
    grid_to_cell = -np.ones((n, n), dtype=int)
    grid_to_cell[inside] = np.arange(np.count_nonzero(inside))

    cell_x = X[inside]
    cell_y = Y[inside]

    n_cells = len(cell_x)

    # --------------------------------------------------------
    # Internal vertical faces (normal in positive x direction)
    # --------------------------------------------------------

    valid_x = inside[:, :-1] & inside[:, 1:]

    face_i_x = grid_to_cell[:, :-1][valid_x]
    face_j_x = grid_to_cell[:, 1:][valid_x]

    # --------------------------------------------------------
    # Internal horizontal faces (normal in positive y direction)
    # --------------------------------------------------------

    valid_y = inside[:-1, :] & inside[1:, :]

    face_i_y = grid_to_cell[:-1, :][valid_y]
    face_j_y = grid_to_cell[1:, :][valid_y]

    # Combine internal faces
    face_i = np.concatenate((face_i_x, face_i_y))
    face_j = np.concatenate((face_j_x, face_j_y))

    face_nx = np.concatenate((np.ones(len(face_i_x)), np.zeros(len(face_i_y))))

    face_ny = np.concatenate((np.zeros(len(face_i_x)), np.ones(len(face_i_y))))

    face_length = np.full(len(face_i), dx)

    face_distance = np.concatenate(
        (np.full(len(face_i_x), dx), np.full(len(face_i_y), dy))
    )

    cell_area = np.full(n_cells, dx * dy)

    return {
        "dx": dx,
        "dy": dy,
        "n_cells": n_cells,
        "cell_x": cell_x,
        "cell_y": cell_y,
        "cell_area": cell_area,
        "grid_to_cell": grid_to_cell,
        "face_i": face_i,
        "face_j": face_j,
        "face_nx": face_nx,
        "face_ny": face_ny,
        "face_length": face_length,
        "face_distance": face_distance,
    }


# ============================================================
# 3. SOURCE CONFIGURATION
# ============================================================


def get_source_positions(N):
    """
    Define source positions along the left shoreline.

    The first source remains at (-R, 0).
    Additional sources are placed symmetrically.
    """

    if N == 1:
        angles = np.array([0.0])

    elif N == 2:
        angles = np.array([0.0, SOURCE_ANGLE])

    elif N == 3:
        angles = np.array([0.0, SOURCE_ANGLE, -SOURCE_ANGLE])

    else:
        raise ValueError("N must be 1, 2 or 3.")

    positions = np.column_stack(
        (-LAKE_RADIUS * np.cos(angles), LAKE_RADIUS * np.sin(angles))
    )

    return positions


# ============================================================
# 4. VELOCITY FIELD
# ============================================================


def get_velocity(source_positions):
    """
    Calculate the uniform velocity field.

    Flow direction is determined by the vector from the
    centroid of the sources towards the lake centre.
    """

    source_centroid = np.mean(source_positions, axis=0)

    theta = np.arctan2(-source_centroid[1], -source_centroid[0])

    ux = VELOCITY_MAGNITUDE * np.cos(theta)
    uy = VELOCITY_MAGNITUDE * np.sin(theta)

    return ux, uy, theta


# ============================================================
# 5. SOURCE DISTRIBUTION
# ============================================================


def calculate_source(mesh, source_positions, N):
    """
    Calculate the total Gaussian phosphorus source field.

    Each source receives an equal fraction of total discharge.

    A factor of 2 compensates for the Gaussian distribution
    being centred on the shoreline.

    Returns:
        source: phosphorus input per unit volume and time
                [g / (m^3 s)]
        source_rate: integrated input rate [g/s]
        discharge_per_source: individual discharge [m^3/s]
    """

    x = mesh["cell_x"]
    y = mesh["cell_y"]

    source = np.zeros(mesh["n_cells"])

    discharge_per_source = Q_TOTAL / N

    for xi, yi in source_positions:
        r_squared = (x - xi) ** 2 + (y - yi) ** 2

        gaussian = (
            1.0 / (2.0 * np.pi * SIGMA**2) * np.exp(-r_squared / (2.0 * SIGMA**2))
        )

        source += SHORELINE_FACTOR * discharge_per_source * C_IN / LAKE_DEPTH * gaussian

    source_rate = np.sum(source * mesh["cell_area"])

    return source, source_rate, discharge_per_source


# ============================================================
# 6. STEADY-STATE FVM MATRIX
# ============================================================


def assemble_static_system(mesh, source, ux, uy):
    """
    Assemble the sparse linear system:

        A @ C = b

    Corresponding to:

        div(D grad(C))
        - div(u C)
        - k C
        + S = 0

    Internal face fluxes are conservative.

    External boundary faces have zero flux.
    Advection uses first-order upwind discretisation.
    Diffusion uses central finite-volume discretisation.
    """

    n_cells = mesh["n_cells"]

    i = mesh["face_i"]
    j = mesh["face_j"]

    nx = mesh["face_nx"]
    ny = mesh["face_ny"]

    face_length = mesh["face_length"]
    face_distance = mesh["face_distance"]

    cell_area = mesh["cell_area"]

    # --------------------------------------------------------
    # Diffusive face conductance
    # --------------------------------------------------------

    conductance = DIFFUSION * face_length / face_distance

    # --------------------------------------------------------
    # Advective face flux
    # --------------------------------------------------------

    velocity_normal = ux * nx + uy * ny

    flux = velocity_normal * face_length

    # --------------------------------------------------------
    # Diffusion matrix
    # --------------------------------------------------------

    rows_diff = np.concatenate((i, i, j, j))
    cols_diff = np.concatenate((i, j, j, i))

    vals_diff = np.concatenate((conductance, -conductance, conductance, -conductance))

    # --------------------------------------------------------
    # Advection matrix: first-order upwind
    # --------------------------------------------------------

    upstream = np.where(flux >= 0.0, i, j)

    rows_adv = np.concatenate((i, j))
    cols_adv = np.concatenate((upstream, upstream))

    vals_adv = np.concatenate((flux, -flux))

    # --------------------------------------------------------
    # Combine diffusion and advection
    # --------------------------------------------------------

    rows = np.concatenate((rows_diff, rows_adv))
    cols = np.concatenate((cols_diff, cols_adv))
    vals = np.concatenate((vals_diff, vals_adv))

    A_transport = coo_matrix((vals, (rows, cols)), shape=(n_cells, n_cells)).tocsr()

    # --------------------------------------------------------
    # Adsorption sink
    # --------------------------------------------------------

    A_adsorption = diags(ADSORPTION * cell_area, format="csr")

    A = A_transport + A_adsorption

    # --------------------------------------------------------
    # Source contribution
    # --------------------------------------------------------

    b = source * cell_area

    return A.tocsr(), b


# ============================================================
# 7. STATIC SOLVER
# ============================================================


def solve_static(mesh, N, output_dir):
    """
    Solve the steady-state concentration distribution
    for a specified number of pollution sources.
    """

    print(f"\nSolving static case: N = {N}")

    # Source positions
    source_positions = get_source_positions(N)

    # Velocity field
    ux, uy, theta = get_velocity(source_positions)

    # Source distribution
    source, source_rate, discharge = calculate_source(mesh, source_positions, N)

    # Assemble linear system
    A, b = assemble_static_system(mesh, source, ux, uy)

    # Solve steady-state equation
    concentration = spsolve(A, b)

    # --------------------------------------------------------
    # Mass balance and numerical diagnostics
    # --------------------------------------------------------

    total_phosphorus = np.sum(concentration * mesh["cell_area"])

    adsorption_rate = ADSORPTION * total_phosphorus

    residual = A @ concentration - b

    relative_residual = np.linalg.norm(residual) / max(np.linalg.norm(b), 1e-30)

    mass_balance_error = abs(source_rate - adsorption_rate) / max(
        abs(source_rate), 1e-30
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(f"Number of cells: {mesh['n_cells']}")
    print(f"Cell width: {mesh['dx']:.3f} m")
    print(f"Flow angle: {np.rad2deg(theta):.3f} degrees")
    print(f"Velocity: ({ux:.6e}, {uy:.6e}) m/s")
    print(f"Discharge per source: {discharge:.6e} m^3/s")
    print(f"Integrated phosphorus input: {source_rate:.6e} g/s")
    print(f"Adsorption rate: {adsorption_rate:.6e} g/s")
    print(f"Total phosphorus mass: {total_phosphorus:.6e} g")
    print(f"Maximum concentration: {np.max(concentration):.6e} g/m^3")
    print(f"Minimum concentration: {np.min(concentration):.6e} g/m^3")
    print(f"Relative solver residual: {relative_residual:.6e}")
    print(f"Mass balance error: {mass_balance_error:.6e}")
    print(f"Source positions: {source_positions}")

    # --------------------------------------------------------
    # Save reusable data for dynamic FVM simulations
    # --------------------------------------------------------

    filename = output_dir / f"{OUTPUT_PREFIX}_N{N}.npz"

    np.savez_compressed(
        filename,
        # Concentration solution
        concentration=concentration,
        # Source distribution
        source=source,
        source_positions=source_positions,
        source_rate=source_rate,
        discharge_per_source=discharge,
        # Velocity field
        ux=ux,
        uy=uy,
        theta=theta,
        # Mesh geometry
        cell_x=mesh["cell_x"],
        cell_y=mesh["cell_y"],
        cell_area=mesh["cell_area"],
        grid_to_cell=mesh["grid_to_cell"],
        # Face connectivity and geometry
        face_i=mesh["face_i"],
        face_j=mesh["face_j"],
        face_nx=mesh["face_nx"],
        face_ny=mesh["face_ny"],
        face_length=mesh["face_length"],
        face_distance=mesh["face_distance"],
        # Numerical parameters
        dx=mesh["dx"],
        dy=mesh["dy"],
        n_cells=mesh["n_cells"],
        # Physical parameters
        diffusion=DIFFUSION,
        adsorption=ADSORPTION,
        lake_radius=LAKE_RADIUS,
        lake_depth=LAKE_DEPTH,
        # Dynamic simulation parameters
        time_step=TIME_STEP,
        simulation_time=SIMULATION_TIME,
    )

    print(f"Saved: {filename}")

    return concentration


# ============================================================
# 8. COMMAND-LINE INTERFACE
# ============================================================


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Static phosphorus transport model using the "
            "Finite Volume Method (FVM).\n\n"
            "Calculate steady-state phosphorus concentration "
            "distributions for different pollution source configurations."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  lake_static --all --output-dir results
      Run all three simulations and save results in results/.

  lake_static --case 1 --output-dir results
      Run only the one-source configuration.

  lake_static --all --output-dir results --plot
      Run all simulations and display the concentration plots.

  lake_static --all --output-dir results --save-plot
      Run all simulations and export a PNG figure.

  lake_static --all --output-dir results --plot --save-plot
      Run all simulations, display plots and export the PNG.

Output:
  .npz files are always saved in the specified output directory.
  PNG export is optional.
        """,
    )

    selection = parser.add_mutually_exclusive_group(required=True)

    selection.add_argument(
        "--all", action="store_true", help="Run all simulations (N = 1, 2 and 3)."
    )

    selection.add_argument(
        "--case",
        type=int,
        choices=[1, 2, 3],
        metavar="N",
        help="Run a specific simulation with N = 1, 2 or 3 sources.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        metavar="PATH",
        help="Mandatory output directory for simulation results.",
    )

    parser.add_argument(
        "--plot", action="store_true", help="Display concentration plots interactively."
    )

    parser.add_argument(
        "--save-plot",
        action="store_true",
        help="Export concentration plots as a PNG in the output directory.",
    )

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    return parser.parse_args()


# ============================================================
# 9. MAIN EXECUTION
# ============================================================


def main():

    args = parse_arguments()

    # Create output directory if necessary
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("========================================")
    print(" STATIC PHOSPHORUS TRANSPORT MODEL")
    print(" Finite Volume Method")
    print("========================================")

    print(f"Output directory: {output_dir.resolve()}")

    # Generate common mesh
    mesh = create_mesh()

    print(f"Computational cells: {mesh['n_cells']}")
    print(f"Actual cell width: {mesh['dx']:.3f} m")

    # Select simulations
    selected_cases = SOURCE_COUNTS if args.all else (args.case,)

    # Run simulations
    for N in selected_cases:
        solve_static(mesh, N, output_dir)

    print("\n========================================")
    print(" STATIC SIMULATIONS COMPLETED")
    print("========================================")

    # Plot if requested or if PNG export is enabled
    if args.plot or args.save_plot:
        show_static(
            source_counts=selected_cases,
            output_dir=output_dir,
            save_figure=args.save_plot,
            show=args.plot,
        )


if __name__ == "__main__":
    main()
