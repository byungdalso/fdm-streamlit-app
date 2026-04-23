import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import cg, gmres, spsolve
from time import perf_counter


class TransientSolveStopped(RuntimeError):
    pass


def default_boundary_conditions():
    return {
        "left": {"type": "flux", "value": 0.0},
        "right": {"type": "flux", "value": 0.0},
        "top": {"type": "dirichlet", "value": 0.0},
        "bottom": {"type": "dirichlet", "value": 1.0},
    }


def normalize_boundary_conditions(boundary_conditions=None):
    bc = default_boundary_conditions()
    if boundary_conditions is None:
        return bc

    for side, spec in boundary_conditions.items():
        side_l = side.lower()
        if side_l not in bc:
            raise ValueError(f"Unknown boundary side: {side}")
        bc_type = spec["type"].lower()
        if bc_type not in {"dirichlet", "flux"}:
            raise ValueError(f"Unsupported boundary type on {side}: {bc_type}")
        bc[side_l] = {"type": bc_type, "value": float(spec["value"])}

    return bc


def build_grid(nx: int = 5, ny: int = 6):
    """Return point-grid and cell-center coordinates on [0,1]x[0,1]."""
    dx = 1.0 / (nx - 1)
    dy = 1.0 / (ny - 1)

    x_nodes = np.linspace(0.0, 1.0, nx)
    y_nodes = np.linspace(0.0, 1.0, ny)
    x_cells = (x_nodes[:-1] + x_nodes[1:]) / 2.0
    y_cells = (y_nodes[:-1] + y_nodes[1:]) / 2.0

    return x_nodes, y_nodes, x_cells, y_cells, dx, dy


def kappa_on_mother_nodes(x_nodes: np.ndarray, y_nodes: np.ndarray, kappa_value: float = 1.0) -> np.ndarray:
    """
    kappa is defined on mother nodes:
        kappa(x,y) = constant
    """
    xx, _ = np.meshgrid(x_nodes, y_nodes)
    return kappa_value * np.ones_like(xx)


def interpolate_kappa_to_cell_centers(kappa_nodes: np.ndarray) -> np.ndarray:
    """
    Bilinear/2D arithmetic interpolation from the four surrounding mother nodes.

    For cell center (i,j),
        kappa_c[i,j] = 0.25 * (
            kappa_n[i,   j  ] + kappa_n[i,   j+1] +
            kappa_n[i+1, j  ] + kappa_n[i+1, j+1]
        )
    """
    return 0.25 * (
        kappa_nodes[:-1, :-1]
        + kappa_nodes[:-1, 1:]
        + kappa_nodes[1:, :-1]
        + kappa_nodes[1:, 1:]
    )


def add_ghost_cells(
    u: np.ndarray,
    boundary_conditions=None,
    kappa_boundary: float = 1.0,
) -> np.ndarray:
    """
    Add one ghost-cell layer for a cell-centered u.

    The physical boundaries lie halfway between the first interior cell center
    and the ghost cell center.

    Dirichlet boundary:

        u_ghost = 2 * u_boundary - u_interior

    Flux boundary with user-defined inward flux q_in:

        u_ghost = u_interior + Delta * q_in / kappa_boundary

    In this code, `flux > 0` means heat enters the domain.
    """
    my, mx = u.shape
    bc = normalize_boundary_conditions(boundary_conditions)
    dx = 1.0 / mx
    dy = 1.0 / my

    u_ext = np.zeros((my + 2, mx + 2), dtype=float)
    u_ext[1:-1, 1:-1] = u

    # Left / right ghost columns
    if bc["left"]["type"] == "dirichlet":
        u_ext[1:-1, 0] = 2.0 * bc["left"]["value"] - u[:, 0]
    else:
        u_ext[1:-1, 0] = u[:, 0] + dx * bc["left"]["value"] / kappa_boundary

    if bc["right"]["type"] == "dirichlet":
        u_ext[1:-1, -1] = 2.0 * bc["right"]["value"] - u[:, -1]
    else:
        u_ext[1:-1, -1] = u[:, -1] + dx * bc["right"]["value"] / kappa_boundary

    # Bottom / top ghost rows
    if bc["bottom"]["type"] == "dirichlet":
        u_ext[0, 1:-1] = 2.0 * bc["bottom"]["value"] - u[0, :]
    else:
        u_ext[0, 1:-1] = u[0, :] + dy * bc["bottom"]["value"] / kappa_boundary

    if bc["top"]["type"] == "dirichlet":
        u_ext[-1, 1:-1] = 2.0 * bc["top"]["value"] - u[-1, :]
    else:
        u_ext[-1, 1:-1] = u[-1, :] + dy * bc["top"]["value"] / kappa_boundary

    # Corner ghosts are not used by the 5-point Laplacian, but we populate them
    # with a simple consistent average so the extended field is fully defined.
    u_ext[0, 0] = 0.5 * (u_ext[0, 1] + u_ext[1, 0])
    u_ext[0, -1] = 0.5 * (u_ext[0, -2] + u_ext[1, -1])
    u_ext[-1, 0] = 0.5 * (u_ext[-2, 0] + u_ext[-1, 1])
    u_ext[-1, -1] = 0.5 * (u_ext[-2, -1] + u_ext[-1, -2])

    return u_ext


def cell_center_laplacian(u_ext: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """
    5-point Laplacian on cell centers using ghost cells.

    For each physical cell center P=(i,j),

        (u_xx + u_yy)_P
        = (u_E - 2u_P + u_W) / dx^2 + (u_N - 2u_P + u_S) / dy^2
    """
    u_p = u_ext[1:-1, 1:-1]
    u_w = u_ext[1:-1, :-2]
    u_e = u_ext[1:-1, 2:]
    u_s = u_ext[:-2, 1:-1]
    u_n = u_ext[2:, 1:-1]

    return (u_e - 2.0 * u_p + u_w) / dx**2 + (u_n - 2.0 * u_p + u_s) / dy**2


def interpolate_cell_to_mother_nodes(
    u: np.ndarray,
    boundary_conditions=None,
    kappa_value: float = 1.0,
) -> np.ndarray:
    """
    Interpolate cell-centered values to physical mother nodes.

    We first build the ghost-cell extension and then use a 4-cell average at
    each physical mother node:

        u_node[I,J] =
            0.25 * (
                u_ext[I,   J  ] + u_ext[I+1, J  ] +
                u_ext[I,   J+1] + u_ext[I+1, J+1]
            )

    Then we overwrite only those physical boundary mother nodes that belong to
    Dirichlet boundaries. Flux boundaries keep the ghost-based interpolation,
    because the temperature itself is not prescribed there.
    """
    bc = normalize_boundary_conditions(boundary_conditions)
    u_ext = add_ghost_cells(u, boundary_conditions=bc, kappa_boundary=kappa_value)
    u_nodes = 0.25 * (
        u_ext[:-1, :-1]
        + u_ext[1:, :-1]
        + u_ext[:-1, 1:]
        + u_ext[1:, 1:]
    )

    if bc["left"]["type"] == "dirichlet":
        u_nodes[:, 0] = bc["left"]["value"]
    if bc["right"]["type"] == "dirichlet":
        u_nodes[:, -1] = bc["right"]["value"]
    if bc["bottom"]["type"] == "dirichlet":
        u_nodes[0, :] = bc["bottom"]["value"]
    if bc["top"]["type"] == "dirichlet":
        u_nodes[-1, :] = bc["top"]["value"]

    if bc["left"]["type"] == "dirichlet" and bc["bottom"]["type"] == "dirichlet":
        u_nodes[0, 0] = 0.5 * (bc["left"]["value"] + bc["bottom"]["value"])
    if bc["right"]["type"] == "dirichlet" and bc["bottom"]["type"] == "dirichlet":
        u_nodes[0, -1] = 0.5 * (bc["right"]["value"] + bc["bottom"]["value"])
    if bc["left"]["type"] == "dirichlet" and bc["top"]["type"] == "dirichlet":
        u_nodes[-1, 0] = 0.5 * (bc["left"]["value"] + bc["top"]["value"])
    if bc["right"]["type"] == "dirichlet" and bc["top"]["type"] == "dirichlet":
        u_nodes[-1, -1] = 0.5 * (bc["right"]["value"] + bc["top"]["value"])

    return u_nodes


def apply_kappa_laplacian(
    u: np.ndarray,
    nx: int = 5,
    ny: int = 6,
    boundary_conditions=None,
    kappa_value: float = 1.0,
):
    """
    Discretize kappa * (u_xx + u_yy) on cell centers.

    kappa is defined on mother nodes and interpolated to cell centers:
        kappa_c[i,j] = average of the four surrounding node values

    Then
        (kappa * (u_xx + u_yy))_ij
        ~= kappa_c[i,j] * [
              (u_E - 2u_P + u_W) / dx^2
            + (u_N - 2u_P + u_S) / dy^2
           ]
    """
    x_nodes, y_nodes, _, _, dx, dy = build_grid(nx=nx, ny=ny)
    kappa_nodes = kappa_on_mother_nodes(x_nodes, y_nodes, kappa_value=kappa_value)
    kappa_cells = interpolate_kappa_to_cell_centers(kappa_nodes)
    u_ext = add_ghost_cells(u, boundary_conditions=boundary_conditions, kappa_boundary=kappa_value)
    lap_u = cell_center_laplacian(u_ext, dx=dx, dy=dy)
    return kappa_cells * lap_u, kappa_cells, lap_u, u_ext, kappa_nodes


def cell_id(i: int, j: int, mx: int) -> int:
    return i * mx + j


def assemble_matrix_and_rhs(
    nx: int = 5,
    ny: int = 6,
    boundary_conditions=None,
    kappa_value: float = 1.0,
):
    """
    Assemble A and b for

        A u + b  ~=  kappa * (u_xx + u_yy)

    on cell centers after eliminating ghost values with mixed
    Dirichlet / flux boundary conditions.
    """
    bc = normalize_boundary_conditions(boundary_conditions)
    x_nodes, y_nodes, _, _, dx, dy = build_grid(nx=nx, ny=ny)
    kappa_nodes = kappa_on_mother_nodes(x_nodes, y_nodes, kappa_value=kappa_value)
    kappa_cells = interpolate_kappa_to_cell_centers(kappa_nodes)

    mx = nx - 1
    my = ny - 1
    n = mx * my

    ii, jj = np.meshgrid(np.arange(my), np.arange(mx), indexing="ij")
    rows = (ii * mx + jj).ravel()
    kappa_flat = kappa_cells.ravel()

    left = jj.ravel() == 0
    right = jj.ravel() == (mx - 1)
    bottom = ii.ravel() == 0
    top = ii.ravel() == (my - 1)
    interior_x = ~(left | right)
    interior_y = ~(bottom | top)

    inv_dx2 = 1.0 / dx**2
    inv_dy2 = 1.0 / dy**2

    row_blocks = []
    col_blocks = []
    data_blocks = []
    b = np.zeros(n, dtype=float)

    # x-direction
    diag_x = -2.0 * inv_dx2 * np.ones(n, dtype=float)
    diag_x[left] = -3.0 * inv_dx2 if bc["left"]["type"] == "dirichlet" else -1.0 * inv_dx2
    diag_x[right] = -3.0 * inv_dx2 if bc["right"]["type"] == "dirichlet" else -1.0 * inv_dx2
    row_blocks.append(rows)
    col_blocks.append(rows)
    data_blocks.append(kappa_flat * diag_x)

    left_rows = rows[left]
    left_kappa = kappa_flat[left]
    row_blocks.append(left_rows)
    col_blocks.append(left_rows + 1)
    data_blocks.append(left_kappa * inv_dx2)
    if bc["left"]["type"] == "dirichlet":
        b[left_rows] += left_kappa * (2.0 * bc["left"]["value"] * inv_dx2)
    else:
        b[left_rows] += left_kappa * (bc["left"]["value"] / dx)

    right_rows = rows[right]
    right_kappa = kappa_flat[right]
    row_blocks.append(right_rows)
    col_blocks.append(right_rows - 1)
    data_blocks.append(right_kappa * inv_dx2)
    if bc["right"]["type"] == "dirichlet":
        b[right_rows] += right_kappa * (2.0 * bc["right"]["value"] * inv_dx2)
    else:
        b[right_rows] += right_kappa * (bc["right"]["value"] / dx)

    interior_x_rows = rows[interior_x]
    interior_x_kappa = kappa_flat[interior_x]
    row_blocks.extend([interior_x_rows, interior_x_rows])
    col_blocks.extend([interior_x_rows - 1, interior_x_rows + 1])
    data_blocks.extend([interior_x_kappa * inv_dx2, interior_x_kappa * inv_dx2])

    # y-direction
    diag_y = -2.0 * inv_dy2 * np.ones(n, dtype=float)
    diag_y[bottom] = -3.0 * inv_dy2 if bc["bottom"]["type"] == "dirichlet" else -1.0 * inv_dy2
    diag_y[top] = -3.0 * inv_dy2 if bc["top"]["type"] == "dirichlet" else -1.0 * inv_dy2
    row_blocks.append(rows)
    col_blocks.append(rows)
    data_blocks.append(kappa_flat * diag_y)

    bottom_rows = rows[bottom]
    bottom_kappa = kappa_flat[bottom]
    row_blocks.append(bottom_rows)
    col_blocks.append(bottom_rows + mx)
    data_blocks.append(bottom_kappa * inv_dy2)
    if bc["bottom"]["type"] == "dirichlet":
        b[bottom_rows] += bottom_kappa * (2.0 * bc["bottom"]["value"] * inv_dy2)
    else:
        b[bottom_rows] += bottom_kappa * (bc["bottom"]["value"] / dy)

    top_rows = rows[top]
    top_kappa = kappa_flat[top]
    row_blocks.append(top_rows)
    col_blocks.append(top_rows - mx)
    data_blocks.append(top_kappa * inv_dy2)
    if bc["top"]["type"] == "dirichlet":
        b[top_rows] += top_kappa * (2.0 * bc["top"]["value"] * inv_dy2)
    else:
        b[top_rows] += top_kappa * (bc["top"]["value"] / dy)

    interior_y_rows = rows[interior_y]
    interior_y_kappa = kappa_flat[interior_y]
    row_blocks.extend([interior_y_rows, interior_y_rows])
    col_blocks.extend([interior_y_rows - mx, interior_y_rows + mx])
    data_blocks.extend([interior_y_kappa * inv_dy2, interior_y_kappa * inv_dy2])

    A = sparse.coo_matrix(
        (np.concatenate(data_blocks), (np.concatenate(row_blocks), np.concatenate(col_blocks))),
        shape=(n, n),
    ).tocsr()

    return A, b, kappa_cells


def plot_matrix_spy(A: sparse.spmatrix) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.spy(A, markersize=8, color="#1f4e79")
    ax.set_title("Spy plot of A for kappa * (u_xx + u_yy)")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    fig.tight_layout()
    plt.show()


def solve_linear_system(
    A: sparse.spmatrix,
    rhs: np.ndarray,
    solver: str = "spsolve",
    maxiter: int = 500,
    rtol: float = 1.0e-8,
    restart: int = 50,
):
    solver_name = solver.lower()

    if solver_name == "spsolve":
        u_vec = spsolve(A, rhs)
        info = 0
        residual = A @ u_vec - rhs
        meta = {
            "solver": "spsolve",
            "converged": True,
            "iterations": 1,
            "info": info,
            "rtol": rtol,
            "restart": restart,
            "maxiter": maxiter,
            "residual_norm": float(np.linalg.norm(residual)),
            "relative_residual_norm": float(np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1.0e-30)),
        }
        return u_vec, meta

    iteration_counter = {"count": 0}

    def count_callback(_):
        iteration_counter["count"] += 1

    if solver_name == "cg":
        u_vec, info = cg(
            A,
            rhs,
            rtol=rtol,
            atol=0.0,
            maxiter=maxiter,
            M=None,
            callback=count_callback,
        )
    elif solver_name == "gmres":
        u_vec, info = gmres(
            A,
            rhs,
            rtol=rtol,
            atol=0.0,
            restart=restart,
            maxiter=maxiter,
            M=None,
            callback=count_callback,
            callback_type="pr_norm",
        )
    else:
        raise ValueError(f"Unsupported solver: {solver}")

    meta = {
        "solver": solver_name,
        "converged": info == 0,
        "iterations": iteration_counter["count"],
        "info": info,
        "rtol": rtol,
        "restart": restart,
        "maxiter": maxiter,
    }
    residual = A @ u_vec - rhs
    meta["residual_norm"] = float(np.linalg.norm(residual))
    meta["relative_residual_norm"] = float(np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1.0e-30))
    return u_vec, meta


def recommend_dt(nx: int, ny: int, kappa_value: float, cfl_value: float) -> float:
    """
    Recommend a time step from a diffusion CFL-like number.

    We use
        CFL = 2 * kappa * dt * (1/dx^2 + 1/dy^2)

    so that explicit FTCS stability corresponds roughly to CFL <= 1.
    Even though backward Euler is unconditionally stable, this still gives a
    sensible accuracy-oriented time-step suggestion.
    """
    if kappa_value <= 0.0:
        raise ValueError("kappa must be positive")
    if cfl_value <= 0.0:
        raise ValueError("CFL must be positive")

    _, _, _, _, dx, dy = build_grid(nx=nx, ny=ny)
    return cfl_value / (2.0 * kappa_value * (1.0 / dx**2 + 1.0 / dy**2))


def run_implicit_transient(
    nx: int = 5,
    ny: int = 6,
    total_time: float = 0.1,
    dt: float = 1.0e-3,
    boundary_conditions=None,
    kappa_value: float = 1.0,
    solver: str = "spsolve",
    maxiter: int = 500,
    rtol: float = 1.0e-8,
    restart: int = 50,
    initial_u: np.ndarray | None = None,
    snapshot_every: int = 1,
    progress_callback=None,
):
    """
    Solve

        du/dt = kappa * (u_xx + u_yy)

    with backward Euler:

        (u^{n+1} - u^n) / dt = A u^{n+1} + b

    where
        A u + b ~= kappa * (u_xx + u_yy)

    Thus each time step solves

        (I - dt A) u^{n+1} = u^n + dt b
    """
    if total_time < 0.0:
        raise ValueError("total_time must be nonnegative")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if snapshot_every <= 0:
        raise ValueError("snapshot_every must be positive")

    assemble_start = perf_counter()
    A, b, kappa_cells = assemble_matrix_and_rhs(
        nx=nx,
        ny=ny,
        boundary_conditions=boundary_conditions,
        kappa_value=kappa_value,
    )

    n_unknowns = A.shape[0]
    nsteps = max(1, int(np.ceil(total_time / dt))) if total_time > 0.0 else 0
    dt_used = (total_time / nsteps) if nsteps > 0 else dt
    step_matrix = sparse.identity(n_unknowns, format="csr") - dt_used * A
    step_rhs_bc = dt_used * b
    assemble_time = perf_counter() - assemble_start

    if initial_u is None:
        u_vec = np.zeros(n_unknowns, dtype=float)
    else:
        initial_array = np.asarray(initial_u, dtype=float)
        if initial_array.shape == (ny - 1, nx - 1):
            u_vec = initial_array.ravel()
        elif initial_array.shape == (n_unknowns,):
            u_vec = initial_array.copy()
        else:
            raise ValueError("initial_u has incompatible shape")

    total_iterations = 0
    last_solver_meta = {
        "solver": solver,
        "converged": True,
        "iterations": 0,
        "info": 0,
        "rtol": rtol,
        "restart": restart,
        "maxiter": maxiter,
        "residual_norm": 0.0,
        "relative_residual_norm": 0.0,
    }

    solve_time_total = 0.0
    snapshot_times = [0.0]
    snapshot_fields = [u_vec.reshape(ny - 1, nx - 1).copy()]

    if progress_callback is not None:
        progress_callback(0, nsteps, 0.0)

    for step_idx in range(nsteps):
        rhs = u_vec + step_rhs_bc
        solve_start = perf_counter()
        new_u_vec, last_solver_meta = solve_linear_system(
            step_matrix,
            rhs,
            solver=solver,
            maxiter=maxiter,
            rtol=rtol,
            restart=restart,
        )
        solve_time_total += perf_counter() - solve_start
        total_iterations += last_solver_meta["iterations"]

        if last_solver_meta["info"] != 0:
            raise RuntimeError(
                f"{last_solver_meta['solver']} failed at step {step_idx + 1}/{nsteps}: "
                f"info={last_solver_meta['info']}, iterations={last_solver_meta['iterations']}, "
                f"residual={last_solver_meta['residual_norm']:.6e}, "
                f"relative_residual={last_solver_meta['relative_residual_norm']:.6e}"
            )

        u_vec = new_u_vec
        step_number = step_idx + 1
        current_time = step_number * dt_used
        if progress_callback is not None:
            should_stop = progress_callback(step_number, nsteps, current_time)
            if should_stop:
                raise TransientSolveStopped(
                    f"Transient solve stopped by user at step {step_number}/{nsteps}, "
                    f"t = {current_time:.6e}"
                )
        if step_number % snapshot_every == 0 or step_number == nsteps:
            snapshot_times.append(current_time)
            snapshot_fields.append(u_vec.reshape(ny - 1, nx - 1).copy())

    u = u_vec.reshape(ny - 1, nx - 1)
    solver_meta = {
        **last_solver_meta,
        "nsteps": nsteps,
        "dt_used": dt_used,
        "total_iterations": total_iterations,
        "final_time": total_time,
        "snapshot_every": snapshot_every,
        "snapshot_count": len(snapshot_times),
    }
    timing = {
        "assemble_time": assemble_time,
        "solve_time": solve_time_total,
    }
    history = {
        "times": snapshot_times,
        "fields": snapshot_fields,
    }
    return u, u_vec, step_matrix, A, b, kappa_cells, solver_meta, timing, history


def solve_system(
    nx: int = 5,
    ny: int = 6,
    boundary_conditions=None,
    kappa_value: float = 1.0,
    solver: str = "spsolve",
    maxiter: int = 500,
    rtol: float = 1.0e-8,
    restart: int = 50,
):
    """
    Solve the homogeneous problem

        kappa * (u_xx + u_yy) = 0

    with mixed Dirichlet / flux data imposed through ghost-cell elimination.
    Since assemble_matrix_and_rhs returns

        A u + b ~= kappa * (u_xx + u_yy),

    the linear system is

        A u = -b.
    """
    assemble_start = perf_counter()
    A, b, kappa_cells = assemble_matrix_and_rhs(
        nx=nx,
        ny=ny,
        boundary_conditions=boundary_conditions,
        kappa_value=kappa_value,
    )
    assemble_time = perf_counter() - assemble_start

    rhs = -b
    solve_start = perf_counter()
    u_vec, solver_meta = solve_linear_system(
        A,
        rhs,
        solver=solver,
        maxiter=maxiter,
        rtol=rtol,
        restart=restart,
    )
    solve_time = perf_counter() - solve_start

    u = u_vec.reshape(ny - 1, nx - 1)
    timing = {
        "assemble_time": assemble_time,
        "solve_time": solve_time,
    }
    return u, u_vec, A, b, rhs, kappa_cells, solver_meta, timing


def plot_cell_center_solution(
    u: np.ndarray,
    nx: int = 5,
    ny: int = 6,
    mode: str = "scatter",
) -> None:
    _, _, x_cells, y_cells, _, _ = build_grid(nx=nx, ny=ny)
    xx, yy = np.meshgrid(x_cells, y_cells)
    fig, ax = plt.subplots(figsize=(8, 7))

    if mode == "scatter":
        mappable = ax.scatter(
            xx.ravel(),
            yy.ravel(),
            c=u.ravel(),
            s=900,
            cmap="viridis",
            edgecolors="#10243e",
            linewidths=1.0,
            marker="s",
        )
    elif mode == "imshow":
        mappable = ax.imshow(
            u,
            cmap="viridis",
            origin="lower",
            extent=[0.0, 1.0, 0.0, 1.0],
            interpolation="none",
            aspect="equal",
        )
    else:
        raise ValueError("mode must be either 'scatter' or 'imshow'")

    for i in range(ny - 1):
        for j in range(nx - 1):
            ax.text(
                x_cells[j],
                y_cells[i],
                f"{u[i, j]:.3f}",
                ha="center",
                va="center",
                color="black",
                fontsize=10,
                fontweight="bold",
            )

    ax.set_title(f"Cell-centered solution from spsolve ({mode})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(np.linspace(0.0, 1.0, nx))
    ax.set_yticks(np.linspace(0.0, 1.0, ny))
    ax.grid(True, color="#d0d7e2", linewidth=0.8, alpha=0.8)
    cbar = fig.colorbar(mappable, ax=ax)
    cbar.set_label("u at cell centers")
    fig.tight_layout()
    plt.show()


def plot_mother_node_solution(
    u_nodes: np.ndarray,
    nx: int = 15,
    ny: int = 16,
    mode: str = "scatter",
) -> None:
    x_nodes, y_nodes, _, _, _, _ = build_grid(nx=nx, ny=ny)
    xx, yy = np.meshgrid(x_nodes, y_nodes)
    fig, ax = plt.subplots(figsize=(8, 7))

    if mode == "scatter":
        mappable = ax.scatter(
            xx.ravel(),
            yy.ravel(),
            c=u_nodes.ravel(),
            s=500,
            cmap="plasma",
            edgecolors="#10243e",
            linewidths=1.0,
            marker="o",
        )
    elif mode == "imshow":
        mappable = ax.imshow(
            u_nodes,
            cmap="plasma",
            origin="lower",
            extent=[0.0, 1.0, 0.0, 1.0],
            interpolation="none",
            aspect="equal",
        )
    else:
        raise ValueError("mode must be either 'scatter' or 'imshow'")

    for i in range(ny):
        for j in range(nx):
            x_text = x_nodes[j]
            ha = "center"
            if j == 0:
                x_text += 0.02
                ha = "left"
            elif j == nx - 1:
                x_text -= 0.02
                ha = "right"
            ax.text(
                x_text,
                y_nodes[i],
                f"{u_nodes[i, j]:.3f}",
                ha=ha,
                va="center",
                color="black",
                fontsize=9,
                fontweight="bold",
                clip_on=False,
            )

    ax.set_title(f"Mother-node values interpolated from cell centers ({mode})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(np.linspace(0.0, 1.0, nx))
    ax.set_yticks(np.linspace(0.0, 1.0, ny))
    ax.grid(True, color="#d0d7e2", linewidth=0.8, alpha=0.8)
    cbar = fig.colorbar(mappable, ax=ax)
    cbar.set_label("u at mother nodes")
    fig.tight_layout()
    plt.show()


def demo():
    nx = 5
    ny = 6
    mx = nx - 1
    my = ny - 1
    boundary_conditions = default_boundary_conditions()
    # Example mixed BC:
    boundary_conditions = {
        "left": {"type": "flux", "value": 0.0},
        "right": {"type": "flux", "value": 0.0},
        "top": {"type": "dirichlet", "value": 0.0},
        "bottom": {"type": "flux", "value": 2.0},
    }

    # Example interior unknowns for directly evaluating the discrete operator.
    u = np.zeros((my, mx), dtype=float)

    operator, kappa_cells, lap_u, u_ext, kappa_nodes = apply_kappa_laplacian(
        u,
        nx=nx,
        ny=ny,
        boundary_conditions=boundary_conditions,
    )

    np.set_printoptions(precision=4, suppress=True)

    print("u on physical cell centers:")
    print(u)
    print()

    print("u with one ghost-cell layer:")
    print(u_ext)
    print()

    print("kappa on mother nodes: kappa(x,y) = 1")
    print(kappa_nodes)
    print()

    print("Interpolated kappa on cell centers:")
    print(kappa_cells)
    print()

    print("Discrete Laplacian (u_xx + u_yy) on cell centers:")
    print(lap_u)
    print()

    print("Discrete operator kappa * (u_xx + u_yy):")
    print(operator)
    print()

    print("Stencil summary:")
    print("  interior: kappa_c * ((u_E - 2u_P + u_W)/dx^2 + (u_N - 2u_P + u_S)/dy^2)")
    print("  left ghost : u_W = 2*1 - u_P")
    print("  right ghost: u_E = 2*2 - u_P")
    print("  bottom ghost: u_S = 2*4 - u_P")
    print("  top ghost   : u_N = 2*3 - u_P")
    print()

    A, b, _ = assemble_matrix_and_rhs(
        nx=nx,
        ny=ny,
        boundary_conditions=boundary_conditions,
    )
    print("Matrix shape:", A.shape)
    print("Matrix nnz:", A.nnz)
    print("Right-hand-side contribution from Dirichlet boundaries:")
    print(b)
    print()
    print("Matrix A (CSR):")
    print(A)

    plot_matrix_spy(A)

    u_sol, u_vec, _, _, rhs, _, solver_meta, timing = solve_system(
        nx=nx,
        ny=ny,
        boundary_conditions=boundary_conditions,
    )
    print()
    print(f"Linear system solved with {solver_meta['solver']}")
    print("System form: A u = -b")
    print(
        f"assemble={timing['assemble_time']:.6f}s, "
        f"solve={timing['solve_time']:.6f}s, "
        f"iterations={solver_meta['iterations']}"
    )
    print("rhs =")
    print(rhs)
    print()
    print("Solution vector u =")
    print(u_vec)
    print()
    print("Solution on cell centers =")
    print(u_sol)

    u_nodes = interpolate_cell_to_mother_nodes(
        u_sol,
        boundary_conditions=boundary_conditions,
    )
    print()
    print("Interpolated solution on mother nodes =")
    print(u_nodes)

    plot_cell_center_solution(u_sol, nx=nx, ny=ny, mode="scatter")
    plot_cell_center_solution(u_sol, nx=nx, ny=ny, mode="imshow")
    plot_mother_node_solution(u_nodes, nx=nx, ny=ny, mode="scatter")
    plot_mother_node_solution(u_nodes, nx=nx, ny=ny, mode="imshow")


if __name__ == "__main__":
    demo()
