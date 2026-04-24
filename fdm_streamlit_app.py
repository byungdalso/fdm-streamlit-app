from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from fdm_kappa_laplacian import (
    default_boundary_conditions,
    interpolate_cell_to_mother_nodes,
    recommend_dt,
    run_implicit_transient,
)


st.set_page_config(page_title="2D FDM Web Viewer", layout="wide")


BOUNDARY_SIDES = ("left", "right", "top", "bottom")


def parse_float(text: str, label: str) -> float:
    value = text.strip()
    if not value:
        raise ValueError(f"{label} cannot be empty")
    return float(value)


def build_boundary_conditions() -> dict:
    defaults = default_boundary_conditions()
    boundary_conditions = {}
    st.sidebar.markdown("### Boundary Conditions")
    for side in BOUNDARY_SIDES:
        with st.sidebar.expander(side.capitalize(), expanded=(side in {"bottom", "top"})):
            bc_type = st.selectbox(
                "Type",
                ["dirichlet", "flux"],
                index=0 if defaults[side]["type"] == "dirichlet" else 1,
                key=f"{side}_type",
            )
            bc_value = st.number_input(
                "Value",
                value=float(defaults[side]["value"]),
                key=f"{side}_value",
                format="%.6f",
            )
        boundary_conditions[side] = {"type": bc_type, "value": bc_value}
    return boundary_conditions


def draw_field(field, nx: int, ny: int, mode: str, tick_count: int, show_grid: bool, show_values: bool, time_value: float):
    fig, ax = plt.subplots(figsize=(7, 6), tight_layout=True)

    if mode == "Cell-centered imshow":
        image = ax.imshow(
            field,
            origin="lower",
            extent=[0.0, 1.0, 0.0, 1.0],
            interpolation="none",
            aspect="equal",
            cmap="viridis",
        )
        x_coords = np.linspace(0.5 / (nx - 1), 1.0 - 0.5 / (nx - 1), nx - 1)
        y_coords = np.linspace(0.5 / (ny - 1), 1.0 - 0.5 / (ny - 1), ny - 1)
        title = "Cell-centered temperature (imshow)"
        cbar_label = "u at cell centers"
        font_size = 8
    else:
        image = ax.imshow(
            field,
            origin="lower",
            extent=[0.0, 1.0, 0.0, 1.0],
            interpolation="none",
            aspect="equal",
            cmap="plasma",
        )
        x_coords = np.linspace(0.0, 1.0, nx)
        y_coords = np.linspace(0.0, 1.0, ny)
        title = "Interpolated mother-node temperature (imshow)"
        cbar_label = "u at mother nodes"
        font_size = 7

    if show_values:
        for i, y in enumerate(y_coords):
            for j, x in enumerate(x_coords):
                ax.text(x, y, f"{field[i, j]:.3f}", ha="center", va="center", color="black", fontsize=font_size)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.set_xticks(np.linspace(0.0, 1.0, tick_count))
    ax.set_yticks(np.linspace(0.0, 1.0, tick_count))
    ax.grid(show_grid, color="#d0d7e2", linewidth=0.8, alpha=0.8)
    ax.text(
        0.03,
        0.97,
        f"t = {time_value:.6e}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="black",
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#666666", alpha=0.9),
    )

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label(cbar_label)
    return fig


def draw_matrix_spy(matrix):
    fig, ax = plt.subplots(figsize=(7, 6), tight_layout=True)
    ax.spy(matrix, markersize=5, color="#1f4e79")
    ax.set_title("Implicit Step Matrix Spy")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    return fig


def run_app():
    st.title("2D FDM Web Viewer")
    st.caption("Implicit transient solver for du/dt = kappa * (u_xx + u_yy)")

    if "dt_text" not in st.session_state:
        st.session_state.dt_text = "1e-3"
    if "cfl_text" not in st.session_state:
        st.session_state.cfl_text = "0.5"
    if "kappa_text" not in st.session_state:
        st.session_state.kappa_text = "1.0"
    if "total_time_text" not in st.session_state:
        st.session_state.total_time_text = "0.1"
    if "simulation_result" not in st.session_state:
        st.session_state.simulation_result = None

    with st.sidebar:
        st.header("Controls")
        nx = st.number_input("Nx (point grid)", min_value=3, max_value=100000, value=5, step=1)
        ny = st.number_input("Ny (point grid)", min_value=3, max_value=100000, value=5, step=1)
        view_mode = st.selectbox("View", ["Cell-centered imshow", "Interpolated mother-node imshow"])
        tick_count = st.slider("Tick count", min_value=2, max_value=25, value=5)
        show_values = st.checkbox("Show values on plot", value=False)
        show_grid = st.checkbox("Show guide lines", value=False)

        st.markdown("### Physics / Time")
        st.session_state.kappa_text = st.text_input("Kappa", value=st.session_state.kappa_text)
        st.session_state.cfl_text = st.text_input("CFL", value=st.session_state.cfl_text)
        st.session_state.dt_text = st.text_input("dt", value=st.session_state.dt_text)
        st.session_state.total_time_text = st.text_input("Total time", value=st.session_state.total_time_text)
        snapshot_every = st.number_input("Snapshot every", min_value=1, max_value=1_000_000, value=1, step=1)

        solver = st.selectbox("Solver", ["spsolve", "cg", "gmres"])
        maxiter = st.number_input("Max iterations", min_value=1, max_value=1_000_000, value=500, step=1)
        rtol_text = st.text_input("Relative tol", value="1e-8")
        restart = st.number_input("GMRES restart", min_value=1, max_value=1_000_000, value=50, step=1, disabled=(solver != "gmres"))

    boundary_conditions = build_boundary_conditions()

    try:
        kappa_value = parse_float(st.session_state.kappa_text, "Kappa")
        cfl_value = parse_float(st.session_state.cfl_text, "CFL")
        dt_value = parse_float(st.session_state.dt_text, "dt")
        total_time = parse_float(st.session_state.total_time_text, "Total time")
        rtol_value = parse_float(rtol_text, "Relative tol")
    except Exception as exc:
        st.error(str(exc))
        return

    recommended_dt = recommend_dt(nx=nx, ny=ny, kappa_value=kappa_value, cfl_value=cfl_value)
    estimated_steps = max(1, int(np.ceil(total_time / recommended_dt))) if total_time > 0.0 else 0
    estimated_snapshots = 1 if estimated_steps == 0 else 1 + (estimated_steps // snapshot_every)
    if estimated_steps > 0 and estimated_steps % snapshot_every != 0:
        estimated_snapshots += 1

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.info(
            f"Recommended dt = `{recommended_dt:.6e}`\n\n"
            f"Estimated steps = `{estimated_steps}`\n\n"
            f"Estimated stored frames = `{estimated_snapshots}`"
        )
    with col_b:
        if st.button("Use recommended dt", use_container_width=True):
            st.session_state.dt_text = f"{recommended_dt:.6e}"
            st.rerun()

    st.markdown(
        """
Backward Euler discretization:

`(u^{n+1} - u^n)/dt = A u^{n+1} + b`

with spatial operator `A u + b ~= kappa (u_xx + u_yy)`, so each step solves

`(I - dt A) u^{n+1} = u^n + dt b`
"""
    )

    run_clicked = st.button("Run / Update", type="primary", use_container_width=True)

    if run_clicked:
        progress_text = st.empty()
        progress_bar = st.progress(0)

        def streamlit_progress(step_number: int, nsteps: int, current_time: float):
            if nsteps <= 0:
                progress_text.info("Preparing transient solve...")
                progress_bar.progress(0)
            else:
                fraction = min(max(step_number / max(nsteps, 1), 0.0), 1.0)
                progress_text.info(
                    f"Running implicit solve: step {step_number}/{nsteps}, "
                    f"t = {current_time:.6e}"
                )
                progress_bar.progress(fraction)
            return False

        with st.spinner("Running implicit transient solve..."):
            try:
                u_final, _, step_matrix, _, _, _, solver_meta, timing, history = run_implicit_transient(
                    nx=nx,
                    ny=ny,
                    total_time=total_time,
                    dt=dt_value,
                    boundary_conditions=boundary_conditions,
                    kappa_value=kappa_value,
                    solver=solver,
                    maxiter=maxiter,
                    rtol=rtol_value,
                    restart=restart,
                    snapshot_every=snapshot_every,
                    progress_callback=streamlit_progress,
                )
            except Exception as exc:
                st.error(str(exc))
                return
        progress_bar.progress(1.0)
        progress_text.success(
            f"Run finished. Final step {solver_meta['nsteps']}/{solver_meta['nsteps']}, "
            f"t = {solver_meta['final_time']:.6e}"
        )

        visualize_start = perf_counter()
        cell_history = history["fields"]
        node_history = [
            interpolate_cell_to_mother_nodes(
                field,
                boundary_conditions=boundary_conditions,
                kappa_value=kappa_value,
            )
            for field in cell_history
        ]
        visualize_time = perf_counter() - visualize_start

        st.session_state.simulation_result = {
            "u_final": u_final,
            "step_matrix": step_matrix,
            "solver_meta": solver_meta,
            "timing": timing,
            "history": history,
            "cell_history": cell_history,
            "node_history": node_history,
            "visualize_time": visualize_time,
            "nx": nx,
            "ny": ny,
            "view_mode": view_mode,
            "tick_count": tick_count,
            "show_grid": show_grid,
            "show_values": show_values,
            "kappa_value": kappa_value,
            "boundary_conditions": boundary_conditions,
            "solver": solver,
            "maxiter": maxiter,
            "rtol": rtol_value,
            "restart": restart,
            "dt_value": dt_value,
            "total_time": total_time,
            "snapshot_every": snapshot_every,
        }

    result = st.session_state.simulation_result
    if result is None:
        st.info("Set parameters and click `Run / Update` to compute snapshots.")
        return

    cell_history = result["cell_history"]
    node_history = result["node_history"]
    history = result["history"]
    step_matrix = result["step_matrix"]
    solver_meta = result["solver_meta"]
    timing = result["timing"]
    visualize_time = result["visualize_time"]
    kappa_value = result["kappa_value"]
    nx = result["nx"]
    ny = result["ny"]
    if not run_clicked:
        # Use current display controls without recomputing.
        result["view_mode"] = view_mode
        result["tick_count"] = tick_count
        result["show_grid"] = show_grid
        result["show_values"] = show_values

    st.success("Run finished.")
    st.markdown(
        "\n".join(
            [
                f"- Solver: `{solver_meta['solver']}`",
                f"- Iterations (last / total): `{solver_meta['iterations']} / {solver_meta['total_iterations']}`",
                f"- Steps: `{solver_meta['nsteps']}`",
                f"- Snapshots stored: `{solver_meta['snapshot_count']}`",
                f"- Kappa: `{kappa_value:.6g}`",
                f"- dt used: `{solver_meta['dt_used']:.6e}`",
                f"- Final time: `{solver_meta['final_time']:.6e}`",
                f"- Residual norm: `{solver_meta['residual_norm']:.6e}`",
                f"- Relative residual: `{solver_meta['relative_residual_norm']:.6e}`",
                f"- Assemble time: `{timing['assemble_time'] * 1000.0:.2f} ms`",
                f"- Solve time: `{timing['solve_time'] * 1000.0:.2f} ms`",
                f"- Visualize time: `{visualize_time * 1000.0:.2f} ms`",
                "- Flux convention: positive flux means heat enters the domain.",
            ]
        )
    )

    snapshot_idx = st.slider(
        "Snapshot index",
        min_value=0,
        max_value=len(history["times"]) - 1,
        value=len(history["times"]) - 1,
        step=1,
    )
    current_time = history["times"][snapshot_idx]
    st.write(f"Current snapshot: step frame `{snapshot_idx}`, time `t = {current_time:.6e}`")

    field_tabs = st.tabs(["Field", "Matrix Spy"])
    with field_tabs[0]:
        if view_mode == "Cell-centered imshow":
            fig = draw_field(
                cell_history[snapshot_idx],
                nx=nx,
                ny=ny,
                mode=view_mode,
                tick_count=tick_count,
                show_grid=show_grid,
                show_values=show_values,
                time_value=current_time,
            )
        else:
            fig = draw_field(
                node_history[snapshot_idx],
                nx=nx,
                ny=ny,
                mode=view_mode,
                tick_count=tick_count,
                show_grid=show_grid,
                show_values=show_values,
                time_value=current_time,
            )
        st.pyplot(fig, clear_figure=True, use_container_width=True)

    with field_tabs[1]:
        spy_fig = draw_matrix_spy(step_matrix)
        st.pyplot(spy_fig, clear_figure=True, use_container_width=True)


if __name__ == "__main__":
    run_app()
