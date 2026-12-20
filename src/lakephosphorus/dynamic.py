"""
DYNAMIC PHOSPHORUS TRANSPORT MODEL
Finite Volume Method with Backward Euler time integration.

Loads a static concentration distribution as the initial condition,
then simulates the time-dependent transport of phosphorus.

Example:
    python dynamic.py --initial-state results/static_N1.npz \
        --case 3 --output-dir dynamic_results
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import factorized


# ============================================================
# 1. MODEL PARAMETERS
# ============================================================

# Lake properties
LAKE_AREA = 2.0e6  # m^2
LAKE_DEPTH = 2.0  # m
LAKE_RADIUS = np.sqrt(LAKE_AREA / np.pi)

# Pollution parameters
C_IN = 0.05  # g/m^3
Q_TOTAL = 3.0e-3  # m^3/s
SIGMA = 5.0  # m

# Transport parameters
DIFFUSION_COEFFICIENT = 0.1  # m^2/s
ADSORPTION_COEFFICIENT = 5.8e-7  # 1/s
VELOCITY_MAGNITUDE = 1.0e-4  # m/s

# Source geometry
SOURCE_ANGLE = np.deg2rad(30.0)

# Temporal discretisation
TOTAL_TIME = 5 * 24 * 3600  # 50 days, seconds
TIME_STEP = 60  # 1 minutes, seconds

# Output settings
SNAPSHOT_INTERVAL = 24 * 360  # Daily snapshots


# ============================================================
# 2. SOURCE CONFIGURATION
# ============================================================


def get_source_positions(N):
    """
    Return source coordinates for N = 1, 2 or 3.
    """

    R = LAKE_RADIUS
    alpha = SOURCE_ANGLE

    positions = [(-R, 0.0)]

    if N >= 2:
        positions.append((-R * np.cos(alpha), R * np.sin(alpha)))

    if N >= 3:
        positions.append((-R * np.cos(alpha), -R * np.sin(alpha)))

    return np.asarray(positions, dtype=float)


def get_velocity(source_positions):
    """
    Calculate the uniform velocity directed from the
    source centroid towards the lake centre.
    """

    source_centroid = np.mean(source_positions, axis=0)

    dx = -source_centroid[0]
    dy = -source_centroid[1]

    theta = np.arctan2(dy, dx)

    ux = VELOCITY_MAGNITUDE * np.cos(theta)
    uy = VELOCITY_MAGNITUDE * np.sin(theta)

    return ux, uy, theta


# ============================================================
# 3. LOAD INITIAL CONDITION
# ============================================================


def load_initial_state(filename):
    """
    Load the static concentration field and mesh coordinates.
    """

    filename = Path(filename)

    if not filename.is_file():
        raise FileNotFoundError(f"Initial state not found: {filename}")

    with np.load(filename) as data:
        required = [
            "cell_x",
            "cell_y",
            "concentration",
            "lake_radius",
            "source_positions",
        ]

        missing = [key for key in required if key not in data]

        if missing:
            raise ValueError(f"Initial state is missing fields: {missing}")

        cell_x = data["cell_x"].copy()
        cell_y = data["cell_y"].copy()
        concentration = data["concentration"].copy()
        radius = float(data["lake_radius"])
        initial_N = len(data["source_positions"])

    if not (len(cell_x) == len(cell_y) == len(concentration)):
        raise ValueError("Inconsistent initial-state array sizes.")

    if np.any(~np.isfinite(concentration)):
        raise ValueError("Initial concentration contains invalid values.")

    if np.any(concentration < 0):
        raise ValueError("Initial concentration contains negative values.")

    if not np.isclose(radius, LAKE_RADIUS, rtol=1e-3):
        raise ValueError("Initial-state lake radius does not match model parameters.")

    return cell_x, cell_y, concentration, radius, initial_N


# ============================================================
# 4. RECONSTRUCT MESH CONNECTIVITY
# ============================================================


def build_mesh(cell_x, cell_y):
    """
    Reconstruct Cartesian mesh connectivity from cell centres.

    Neighbouring cells share a face. Missing neighbours at
    the circular boundary are treated as impermeable faces.
    """

    x_values = np.unique(cell_x)
    y_values = np.unique(cell_y)

    dx_x = np.median(np.diff(x_values))
    dx_y = np.median(np.diff(y_values))

    if not np.isclose(dx_x, dx_y, rtol=1e-3):
        raise ValueError("The saved mesh is not uniformly spaced.")

    dx = 0.5 * (dx_x + dx_y)

    x_index = np.rint((cell_x - x_values[0]) / dx).astype(int)

    y_index = np.rint((cell_y - y_values[0]) / dx).astype(int)

    cell_map = {(ix, iy): i for i, (ix, iy) in enumerate(zip(x_index, y_index))}

    i_faces = []
    j_faces = []
    directions = []

    for i, (ix, iy) in enumerate(zip(x_index, y_index)):
        # Right neighbour
        j = cell_map.get((ix + 1, iy))

        if j is not None:
            i_faces.append(i)
            j_faces.append(j)
            directions.append((1.0, 0.0))

        # Upper neighbour
        j = cell_map.get((ix, iy + 1))

        if j is not None:
            i_faces.append(i)
            j_faces.append(j)
            directions.append((0.0, 1.0))

    return {
        "n_cells": len(cell_x),
        "dx": dx,
        "cell_area": dx**2,
        "i_faces": np.asarray(i_faces, dtype=int),
        "j_faces": np.asarray(j_faces, dtype=int),
        "directions": np.asarray(directions, dtype=float),
    }


# ============================================================
# 5. CONSTRUCT SOURCE TERM
# ============================================================


def calculate_source_term(cell_x, cell_y, source_positions):
    """
    Calculate the total phosphorus source term.

    A factor of 2 compensates for the approximately half
    of each Gaussian distribution lying outside the lake.
    """

    N = len(source_positions)
    Q_i = Q_TOTAL / N

    source = np.zeros_like(cell_x, dtype=float)

    for sx, sy in source_positions:
        distance_squared = (cell_x - sx) ** 2 + (cell_y - sy) ** 2

        gaussian = (
            1.0
            / (2.0 * np.pi * SIGMA**2)
            * np.exp(-distance_squared / (2.0 * SIGMA**2))
        )

        source += 2.0 * Q_i * C_IN / LAKE_DEPTH * gaussian

    return source


# ============================================================
# 6. BUILD FINITE VOLUME OPERATOR
# ============================================================


def build_operator(mesh, ux, uy):
    """
    Construct the spatial operator L such that:

        dC/dt = L @ C + S

    Includes:
        - Upwind advection
        - Central diffusive fluxes
        - First-order adsorption

    Boundary faces have zero normal flux.
    """

    n = mesh["n_cells"]
    dx = mesh["dx"]
    area = mesh["cell_area"]

    i = mesh["i_faces"]
    j = mesh["j_faces"]

    directions = mesh["directions"]

    rows = []
    cols = []
    values = []

    # --------------------------------------------------------
    # Internal face fluxes
    # --------------------------------------------------------

    for face in range(len(i)):
        cell_i = i[face]
        cell_j = j[face]

        nx, ny = directions[face]

        # Advective volumetric flux through the face
        flux = (ux * nx + uy * ny) * dx

        # Diffusive conductance divided by cell area
        diffusion = DIFFUSION_COEFFICIENT / dx**2

        # Diffusion contributions
        rows.extend([cell_i, cell_i, cell_j, cell_j])
        cols.extend([cell_i, cell_j, cell_i, cell_j])

        values.extend(
            [
                -diffusion,
                diffusion,
                diffusion,
                -diffusion,
            ]
        )

        # Upwind advection contributions
        if flux >= 0.0:
            # Flow from cell i to cell j
            rows.extend([cell_i, cell_j])
            cols.extend([cell_i, cell_i])

            values.extend(
                [
                    -flux / area,
                    flux / area,
                ]
            )

        else:
            # Flow from cell j to cell i
            rows.extend([cell_i, cell_j])
            cols.extend([cell_j, cell_j])

            values.extend(
                [
                    -flux / area,
                    flux / area,
                ]
            )

    # Adsorption reaction
    diagonal = np.arange(n)

    rows.extend(diagonal)
    cols.extend(diagonal)

    values.extend([-ADSORPTION_COEFFICIENT] * n)

    operator = coo_matrix(
        (values, (rows, cols)),
        shape=(n, n),
    ).tocsc()

    operator.sum_duplicates()

    return operator


# ============================================================
# 7. BACKWARD EULER SOLVER
# ============================================================


def solve_dynamic(
    initial_state,
    dynamic_sources,
    output_dir,
):
    """
    Run the time-dependent simulation using Backward Euler.

    The system matrix is factorised once and reused at
    every time step.
    """

    cell_x, cell_y, concentration, radius, initial_N = initial_state

    N = dynamic_sources

    # Source configuration
    source_positions = get_source_positions(N)

    # Velocity
    ux, uy, theta = get_velocity(source_positions)

    # Mesh
    mesh = build_mesh(cell_x, cell_y)

    # Source term
    source = calculate_source_term(
        cell_x,
        cell_y,
        source_positions,
    )

    # Spatial operator
    operator = build_operator(mesh, ux, uy)

    # Backward Euler matrix
    n_cells = mesh["n_cells"]

    system_matrix = eye(n_cells, format="csc") - TIME_STEP * operator

    # Factorise once
    print("\nFactorising system matrix...")

    solve_linear = factorized(system_matrix)

    # --------------------------------------------------------
    # Simulation information
    # --------------------------------------------------------

    n_steps = int(TOTAL_TIME / TIME_STEP)

    snapshot_steps = max(1, round(SNAPSHOT_INTERVAL / TIME_STEP))

    snapshots = [concentration.copy()]
    snapshot_times = [0.0]

    cell_area = mesh["cell_area"]

    print("\n========================================")
    print(" DYNAMIC PHOSPHORUS TRANSPORT MODEL")
    print("========================================")

    print(f"Number of cells: {n_cells}")
    print(f"Cell width: {mesh['dx']:.3f} m")
    print(f"Initial concentration: loaded from NPZ")
    print(f"Dynamic source count: N = {N}")
    print(f"Flow angle: {np.rad2deg(theta):.3f} degrees")
    print(f"Velocity: ({ux:.6e}, {uy:.6e}) m/s")
    print(f"Time step: {TIME_STEP} s")
    print(f"Number of steps: {n_steps}")
    print(f"Total simulation time: {TOTAL_TIME / 86400:.1f} days")

    print(f"Discharge per source: {Q_TOTAL / N:.6e} m^3/s")

    # --------------------------------------------------------
    # Initial mass
    # --------------------------------------------------------

    initial_mass = LAKE_DEPTH * np.sum(concentration) * cell_area

    print(f"Initial phosphorus mass: {initial_mass:.6e} g")

    # --------------------------------------------------------
    # Time integration
    # --------------------------------------------------------

    print("\nStarting time integration...")

    for step in range(1, n_steps + 1):
        rhs = concentration + TIME_STEP * source

        concentration = solve_linear(rhs)

        # Avoid insignificant negative round-off errors
        concentration = np.maximum(concentration, 0.0)

        # Store snapshots
        if step % snapshot_steps == 0:
            snapshots.append(concentration.copy())

            snapshot_times.append(step * TIME_STEP / 86400.0)

        # Progress information
        if step % 720 == 0 or step == n_steps:
            day = step * TIME_STEP / 86400.0

            mass = LAKE_DEPTH * np.sum(concentration) * cell_area

            print(
                f"Day {day:6.1f} / "
                f"{TOTAL_TIME / 86400:.1f} | "
                f"Maximum C: {np.max(concentration):.6e} | "
                f"Mass: {mass:.6e} g"
            )

    # --------------------------------------------------------
    # Final diagnostics
    # --------------------------------------------------------

    final_mass = LAKE_DEPTH * np.sum(concentration) * cell_area

    adsorption_rate = (
        LAKE_DEPTH * ADSORPTION_COEFFICIENT * np.sum(concentration) * cell_area
    )

    input_rate = LAKE_DEPTH * np.sum(source) * cell_area

    print("\n========================================")
    print(" SIMULATION COMPLETED")
    print("========================================")

    print(f"Final phosphorus mass: {final_mass:.6e} g")
    print(f"Maximum concentration: {np.max(concentration):.6e} g/m^3")
    print(f"Minimum concentration: {np.min(concentration):.6e} g/m^3")
    print(f"Phosphorus input rate: {input_rate:.6e} g/s")
    print(f"Final adsorption rate: {adsorption_rate:.6e} g/s")

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = output_dir / f"dynamic_initial_N{initial_N}_new_N{N}.npz"

    np.savez_compressed(
        filename,
        # Mesh
        cell_x=cell_x,
        cell_y=cell_y,
        cell_area=cell_area,
        lake_radius=radius,
        # Initial and final states
        initial_concentration=initial_state[2],
        concentration=concentration,
        # Temporal snapshots
        concentration_snapshots=np.asarray(snapshots),
        snapshot_times_days=np.asarray(snapshot_times),
        # Source information
        source_positions=source_positions,
        source_count=N,
        # Model parameters
        velocity=VELOCITY_MAGNITUDE,
        velocity_x=ux,
        velocity_y=uy,
        diffusion=DIFFUSION_COEFFICIENT,
        adsorption=ADSORPTION_COEFFICIENT,
        discharge=Q_TOTAL,
        time_step=TIME_STEP,
        total_time=TOTAL_TIME,
    )

    print(f"\nSaved dynamic results: {filename}")

    return concentration


# ============================================================
# 8. COMMAND-LINE INTERFACE
# ============================================================


def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Dynamic phosphorus transport model using "
            "the Finite Volume Method and implicit "
            "Backward Euler time integration."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:

  python dynamic.py --initial-state results/static_N1.npz \
      --case 3 --output-dir dynamic_results

      Load the one-source static state and run with
      three dynamic pollution sources.

  python dynamic.py --initial-state results/static_N2.npz \
      --case 2 --output-dir dynamic_results

      Continue with two pollution sources.

  python dynamic.py --initial-state results/static_N3.npz \
      --case 1 --output-dir dynamic_results

      Change from three initial sources to one dynamic source.

Output:

  dynamic_N1.npz
  dynamic_N2.npz
  dynamic_N3.npz

  Each file contains the final concentration field and
  daily concentration snapshots.
        """,
    )

    parser.add_argument(
        "--initial-state",
        type=Path,
        required=True,
        metavar="FILE",
        help="Static NPZ file containing the initial concentration field.",
    )

    parser.add_argument(
        "--case",
        type=int,
        required=True,
        choices=[1, 2, 3],
        metavar="N",
        help="Number of pollution sources during the dynamic simulation.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        metavar="PATH",
        help="Directory where dynamic simulation results are saved.",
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

    print("Loading initial concentration distribution...")

    initial_state = load_initial_state(args.initial_state)

    solve_dynamic(
        initial_state=initial_state,
        dynamic_sources=args.case,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
