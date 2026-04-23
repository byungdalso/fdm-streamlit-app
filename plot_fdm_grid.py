from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def main() -> None:
    # Point-grid counts on [0, 1] x [0, 1]
    nx = 5
    ny = 6

    dx = 1.0 / (nx - 1)
    dy = 1.0 / (ny - 1)

    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)

    # Cell centers: j = 0..nx-2, i = 0..ny-2
    xc = (x[:-1] + x[1:]) / 2.0
    yc = (y[:-1] + y[1:]) / 2.0

    fig, ax = plt.subplots(figsize=(14, 9))

    ghost_fill = "#d9dde3"
    ghost_edge = "#7b8794"

    # One ghost-cell layer around the physical domain for boundary-condition handling.
    for j in range(nx - 1):
        ax.add_patch(
            Rectangle((j * dx, -dy), dx, dy, facecolor=ghost_fill, edgecolor="none", alpha=0.45, zorder=-1)
        )
        ax.add_patch(
            Rectangle((j * dx, 1.0), dx, dy, facecolor=ghost_fill, edgecolor="none", alpha=0.45, zorder=-1)
        )
    for i in range(ny - 1):
        ax.add_patch(
            Rectangle((-dx, i * dy), dx, dy, facecolor=ghost_fill, edgecolor="none", alpha=0.45, zorder=-1)
        )
        ax.add_patch(
            Rectangle((1.0, i * dy), dx, dy, facecolor=ghost_fill, edgecolor="none", alpha=0.45, zorder=-1)
        )

    # Ghost corners complete the outer ghost layer.
    ghost_corner_boxes = [
        (-dx, -dy),
        (1.0, -dy),
        (-dx, 1.0),
        (1.0, 1.0),
    ]
    for x0, y0 in ghost_corner_boxes:
        ax.add_patch(
            Rectangle((x0, y0), dx, dy, facecolor=ghost_fill, edgecolor="none", alpha=0.45, zorder=-1)
        )

    # Grid lines
    for xv in x:
        ax.plot([xv, xv], [0.0, 1.0], color="#9aa7bd", lw=1.0, zorder=1)
    for yv in y:
        ax.plot([0.0, 1.0], [yv, yv], color="#9aa7bd", lw=1.0, zorder=1)

    # Boundary
    ax.plot([0, 1], [0, 0], color="#10243e", lw=2.0, zorder=2)
    ax.plot([0, 1], [1, 1], color="#10243e", lw=2.0, zorder=2)
    ax.plot([0, 0], [0, 1], color="#10243e", lw=2.0, zorder=2)
    ax.plot([1, 1], [0, 1], color="#10243e", lw=2.0, zorder=2)

    # Dashed outline of the outer ghost-cell box.
    ax.plot([-dx, 1.0 + dx], [-dy, -dy], color=ghost_edge, lw=1.4, ls="--", zorder=1)
    ax.plot([-dx, 1.0 + dx], [1.0 + dy, 1.0 + dy], color=ghost_edge, lw=1.4, ls="--", zorder=1)
    ax.plot([-dx, -dx], [-dy, 1.0 + dy], color=ghost_edge, lw=1.4, ls="--", zorder=1)
    ax.plot([1.0 + dx, 1.0 + dx], [-dy, 1.0 + dy], color=ghost_edge, lw=1.4, ls="--", zorder=1)

    # Pre-classify cell regions so later discretization can treat
    # left/right/top/bottom and the four corner cells separately.
    cell_region_colors = {
        "Left Bottom": "#d73027",
        "Bottom": "#fc8d59",
        "Right Bottom": "#fdae61",
        "Left": "#4575b4",
        "Interior": "#eef4fb",
        "Right": "#91bfdb",
        "Left Top": "#1a9850",
        "Top": "#66bd63",
        "Right Top": "#a6d96a",
    }

    for i in range(ny - 1):
        for j in range(nx - 1):
            if i == 0 and j == 0:
                region = "Left Bottom"
            elif i == 0 and j == nx - 2:
                region = "Right Bottom"
            elif i == ny - 2 and j == 0:
                region = "Left Top"
            elif i == ny - 2 and j == nx - 2:
                region = "Right Top"
            elif i == 0:
                region = "Bottom"
            elif i == ny - 2:
                region = "Top"
            elif j == 0:
                region = "Left"
            elif j == nx - 2:
                region = "Right"
            else:
                region = "Interior"

            rect = Rectangle(
                (j * dx, i * dy),
                dx,
                dy,
                facecolor=cell_region_colors[region],
                edgecolor="none",
                alpha=0.22,
                zorder=0,
            )
            ax.add_patch(rect)

    # Mother nodes remain visible because kappa is defined here.
    xx, yy = np.meshgrid(x, y)
    ax.scatter(xx, yy, s=28, color="#10243e", label="mother nodes", zorder=3)

    # Cell-center unknowns
    centers_x = []
    centers_y = []
    for i in range(ny - 1):
        for j in range(nx - 1):
            centers_x.append((j + 0.5) * dx)
            centers_y.append((i + 0.5) * dy)
    ax.scatter(
        centers_x,
        centers_y,
        s=60,
        color="#1f78b4",
        label="cell centers",
        zorder=4,
    )

    ghost_centers_x = []
    ghost_centers_y = []
    for j in range(nx - 1):
        ghost_centers_x.extend([(j + 0.5) * dx, (j + 0.5) * dx])
        ghost_centers_y.extend([-0.5 * dy, 1.0 + 0.5 * dy])
    for i in range(ny - 1):
        ghost_centers_x.extend([-0.5 * dx, 1.0 + 0.5 * dx])
        ghost_centers_y.extend([(i + 0.5) * dy, (i + 0.5) * dy])
    ghost_centers_x.extend([-0.5 * dx, 1.0 + 0.5 * dx, -0.5 * dx, 1.0 + 0.5 * dx])
    ghost_centers_y.extend([-0.5 * dy, -0.5 * dy, 1.0 + 0.5 * dy, 1.0 + 0.5 * dy])
    ax.scatter(
        ghost_centers_x,
        ghost_centers_y,
        s=52,
        color=ghost_edge,
        marker="s",
        alpha=0.85,
        label="ghost cell centers",
        zorder=3,
    )

    # Labels on each cell center
    for i in range(ny - 1):
        for j in range(nx - 1):
            xij = (j + 0.5) * dx
            yij = (i + 0.5) * dy
            cell_id = i * (nx - 1) + j

            ax.text(
                xij,
                yij + 0.035,
                f"#{cell_id}",
                color="#8b1e3f",
                fontsize=10,
                ha="center",
                va="bottom",
                zorder=5,
            )
            ax.text(
                xij,
                yij - 0.035,
                f"({i},{j})",
                color="#1f78b4",
                fontsize=9,
                ha="center",
                va="top",
                zorder=5,
            )

    ghost_label_style = dict(
        color="#5b6570",
        fontsize=8,
        ha="center",
        va="center",
        zorder=5,
    )
    for j in range(nx - 1):
        ax.text((j + 0.5) * dx, -0.5 * dy, f"G(0,{j})", **ghost_label_style)
        ax.text((j + 0.5) * dx, 1.0 + 0.5 * dy, f"G(T,{j})", **ghost_label_style)
    for i in range(ny - 1):
        ax.text(-0.5 * dx, (i + 0.5) * dy, f"G({i},L)", rotation=90, **ghost_label_style)
        ax.text(1.0 + 0.5 * dx, (i + 0.5) * dy, f"G({i},R)", rotation=90, **ghost_label_style)

    # Labels on each mother node
    for i in range(ny):
        for j in range(nx):
            xij = j * dx
            yij = i * dy
            node_id = i * nx + j

            ax.text(
                xij,
                yij + 0.018,
                f"N{node_id}",
                color="#7a3e00",
                fontsize=8,
                ha="center",
                va="bottom",
                zorder=5,
                bbox=dict(
                    boxstyle="round,pad=0.12",
                    facecolor="#fff4e8",
                    edgecolor="none",
                    alpha=0.9,
                ),
            )
            ax.text(
                xij + 0.018,
                yij - 0.012,
                f"({i},{j})",
                color="#4b5563",
                fontsize=7.5,
                ha="left",
                va="top",
                zorder=5,
                bbox=dict(
                    boxstyle="round,pad=0.10",
                    facecolor="#f8fafc",
                    edgecolor="none",
                    alpha=0.9,
                ),
            )

    ax.set_title(
        "[0,1] x [0,1] point grid with cell-centered unknowns\n"
        f"Nx = {nx}, Ny = {ny},  dx = {dx:.2f}, dy = {dy:.2f}",
        fontsize=14,
    )
    ax.set_xlabel("x  (j-direction)")
    ax.set_ylabel("y  (i-direction)")
    ax.set_aspect("equal")
    ax.set_xlim(-0.33, 1.42)
    ax.set_ylim(-0.24, 1.26)
    ax.legend(loc="upper right")
    ax.grid(False)

    # Tick marks at the point-grid locations
    ax.set_xticks(x)
    ax.set_yticks(y)

    # Indexing note
    note = (
        "0-based indexing:\n"
        "mother node (i,j): i = 0..5, j = 0..4\n"
        "node id = i*Nx + j\n"
        "cell center (i,j): i = 0..4, j = 0..3\n"
        "cell id = i*(Nx-1) + j"
    )
    ax.text(
        1.08,
        0.68,
        note,
        fontsize=10,
        va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7fbff", edgecolor="#9aa7bd"),
    )

    coord_note = (
        "kappa is defined on mother nodes\n"
        "(the black point grid), not on cells."
    )
    ax.text(
        1.08,
        0.43,
        coord_note,
        fontsize=10,
        va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff8f1", edgecolor="#d6a56a"),
    )

    boundary_note = (
        "Colored cell classes:\n"
        "left / right / bottom / top\n"
        "and 4 corners are separated."
    )
    ax.text(
        1.08,
        0.25,
        boundary_note,
        fontsize=10,
        va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5fbf7", edgecolor="#7fb48b"),
    )

    ghost_note = (
        "Ghost cell centers are shaded outside the domain.\n"
        "These are convenient for boundary conditions\n"
        "before discretizing kappa * (u_xx + u_yy)."
    )
    ax.text(
        1.08,
        0.08,
        ghost_note,
        fontsize=10,
        va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f2f4f7", edgecolor=ghost_edge),
    )

    out_path = Path(__file__).with_name("fdm_grid_2d_centers_from_python.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
