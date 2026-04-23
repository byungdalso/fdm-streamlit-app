import sys
from time import perf_counter

import numpy as np
from matplotlib.figure import Figure

from fdm_kappa_laplacian import (
    TransientSolveStopped,
    default_boundary_conditions,
    interpolate_cell_to_mother_nodes,
    recommend_dt,
    run_implicit_transient,
)


QT_BINDING = None

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QDoubleValidator
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSpinBox,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

    QT_BINDING = "PySide6"
except ImportError:
    try:
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QDoubleValidator
        from PyQt6.QtWidgets import (
            QApplication,
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QFormLayout,
            QGridLayout,
            QGroupBox,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QMainWindow,
            QMessageBox,
            QPushButton,
            QScrollArea,
            QSizePolicy,
            QSpinBox,
            QTabWidget,
            QVBoxLayout,
            QWidget,
        )
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

        QT_BINDING = "PyQt6"
    except ImportError:
        try:
            from PyQt5.QtCore import Qt
            from PyQt5.QtGui import QDoubleValidator
            from PyQt5.QtWidgets import (
                QApplication,
                QCheckBox,
                QComboBox,
                QDoubleSpinBox,
                QFormLayout,
                QGridLayout,
                QGroupBox,
                QHBoxLayout,
                QLabel,
                QLineEdit,
                QMainWindow,
                QMessageBox,
                QPushButton,
                QScrollArea,
                QSizePolicy,
                QSpinBox,
                QTabWidget,
                QVBoxLayout,
                QWidget,
            )
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

            QT_BINDING = "PyQt5"
        except ImportError:
            QT_BINDING = None


BOUNDARY_SIDES = ("left", "right", "top", "bottom")


class MplCanvas(FigureCanvas):
    def __init__(self):
        self.figure = Figure(figsize=(7, 6), tight_layout=True)
        self.axes = self.figure.add_subplot(111)
        super().__init__(self.figure)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)


class BoundaryControl(QGroupBox):
    def __init__(self, title: str, bc_type: str, value: float):
        super().__init__(title)
        layout = QFormLayout()

        self.type_combo = QComboBox()
        self.type_combo.addItems(["dirichlet", "flux"])
        self.type_combo.setCurrentText(bc_type)

        self.value_spin = QDoubleSpinBox()
        self.value_spin.setRange(-1.0e6, 1.0e6)
        self.value_spin.setDecimals(6)
        self.value_spin.setValue(value)

        layout.addRow("Type", self.type_combo)
        layout.addRow("Value", self.value_spin)
        self.setLayout(layout)

    def get_boundary_spec(self):
        return {
            "type": self.type_combo.currentText(),
            "value": self.value_spin.value(),
        }


def make_scientific_line_edit(text: str) -> QLineEdit:
    line_edit = QLineEdit(text)
    validator = QDoubleValidator()
    validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
    line_edit.setValidator(validator)
    return line_edit


class FDMViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"2D FDM Qt Viewer ({QT_BINDING})")
        self.resize(1200, 800)

        self.field_canvas = MplCanvas()
        self.spy_canvas = MplCanvas()

        default_bc = default_boundary_conditions()
        self.boundary_controls = {
            side: BoundaryControl(
                side.capitalize(),
                default_bc[side]["type"],
                default_bc[side]["value"],
            )
            for side in BOUNDARY_SIDES
        }

        self.nx_spin = QSpinBox()
        self.nx_spin.setRange(3, 100000)
        self.nx_spin.setValue(5)
        self.nx_spin.setMaximumWidth(120)

        self.ny_spin = QSpinBox()
        self.ny_spin.setRange(3, 100000)
        self.ny_spin.setValue(5)
        self.ny_spin.setMaximumWidth(120)

        self.view_combo = QComboBox()
        self.view_combo.addItems(
            [
                "Cell-centered imshow",
                "Interpolated mother-node imshow",
            ]
        )
        self.view_combo.currentTextChanged.connect(self.refresh_current_snapshot_view)

        self.show_values_checkbox = QCheckBox("Show values on plot")
        self.show_values_checkbox.setChecked(False)
        self.show_values_checkbox.toggled.connect(self.refresh_current_snapshot_view)

        self.show_grid_checkbox = QCheckBox("Show guide lines")
        self.show_grid_checkbox.setChecked(False)
        self.show_grid_checkbox.toggled.connect(self.refresh_current_snapshot_view)

        self.tick_count_spin = QSpinBox()
        self.tick_count_spin.setRange(2, 25)
        self.tick_count_spin.setValue(5)
        self.tick_count_spin.valueChanged.connect(self.refresh_current_snapshot_view)

        self.solver_combo = QComboBox()
        self.solver_combo.addItems(["spsolve", "cg", "gmres"])
        self.solver_combo.currentTextChanged.connect(self.update_solver_controls)

        self.maxiter_spin = QSpinBox()
        self.maxiter_spin.setRange(1, 1_000_000)
        self.maxiter_spin.setValue(500)

        self.rtol_edit = make_scientific_line_edit("1e-8")

        self.restart_spin = QSpinBox()
        self.restart_spin.setRange(1, 1_000_000)
        self.restart_spin.setValue(50)

        self.kappa_edit = make_scientific_line_edit("1.0")
        self.cfl_edit = make_scientific_line_edit("0.5")
        self.dt_edit = make_scientific_line_edit("1e-3")
        self.total_time_edit = make_scientific_line_edit("0.1")
        self.snapshot_every_spin = QSpinBox()
        self.snapshot_every_spin.setRange(1, 1_000_000)
        self.snapshot_every_spin.setValue(1)
        self.recommend_dt_button = QPushButton("Recommend dt from CFL")
        self.recommend_dt_button.clicked.connect(self.update_recommended_dt)
        self.recommendation_label = QLabel("Recommended dt and estimated steps will appear here.")
        self.recommendation_label.setWordWrap(True)

        self.snapshot_combo = QComboBox()
        self.snapshot_combo.currentIndexChanged.connect(self.refresh_current_snapshot_view)
        self.current_time_label = QLabel("Current snapshot time: t = 0.000000e+00")
        self.current_time_label.setWordWrap(True)

        self.history_fields = []
        self.history_times = []
        self.latest_step_matrix = None
        self.latest_nx = None
        self.latest_ny = None
        self.latest_u_nodes_history = []
        self.stop_requested = False
        self.is_running = False

        self.solve_button = QPushButton("Run / Update")
        self.solve_button.clicked.connect(self.update_plot)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.request_stop)
        self.stop_button.setEnabled(False)

        self.status_label = QLabel("Set boundary conditions, then click Solve / Update.")
        self.status_label.setWordWrap(True)

        control_layout = QVBoxLayout()

        grid_group = QGroupBox("Grid")
        grid_form = QFormLayout()
        grid_form.addRow("Nx (point grid)", self.nx_spin)
        grid_form.addRow("Ny (point grid)", self.ny_spin)
        grid_form.addRow("View", self.view_combo)
        grid_form.addRow("Tick count", self.tick_count_spin)
        grid_form.addRow("", self.show_values_checkbox)
        grid_form.addRow("", self.show_grid_checkbox)
        grid_group.setLayout(grid_form)
        control_layout.addWidget(grid_group)

        solver_group = QGroupBox("Solver")
        solver_form = QFormLayout()
        solver_form.addRow("Kappa", self.kappa_edit)
        solver_form.addRow("CFL", self.cfl_edit)
        solver_form.addRow("dt", self.dt_edit)
        solver_form.addRow("Total time", self.total_time_edit)
        solver_form.addRow("Snapshot every", self.snapshot_every_spin)
        solver_form.addRow("", self.recommend_dt_button)
        solver_form.addRow("", self.recommendation_label)
        solver_form.addRow("Method", self.solver_combo)
        solver_form.addRow("Max iterations", self.maxiter_spin)
        solver_form.addRow("Relative tol", self.rtol_edit)
        solver_form.addRow("GMRES restart", self.restart_spin)
        solver_group.setLayout(solver_form)
        control_layout.addWidget(solver_group)

        snapshot_group = QGroupBox("Time Snapshots")
        snapshot_form = QFormLayout()
        snapshot_form.addRow("Snapshot", self.snapshot_combo)
        snapshot_form.addRow("", self.current_time_label)
        snapshot_group.setLayout(snapshot_form)
        control_layout.addWidget(snapshot_group)

        bc_grid = QGridLayout()
        bc_grid.addWidget(self.boundary_controls["left"], 0, 0)
        bc_grid.addWidget(self.boundary_controls["right"], 0, 1)
        bc_grid.addWidget(self.boundary_controls["top"], 1, 0)
        bc_grid.addWidget(self.boundary_controls["bottom"], 1, 1)

        bc_group = QGroupBox("Boundary Conditions")
        bc_group.setLayout(bc_grid)
        control_layout.addWidget(bc_group)

        button_row = QHBoxLayout()
        button_row.addWidget(self.solve_button)
        button_row.addWidget(self.stop_button)
        control_layout.addLayout(button_row)
        control_layout.addWidget(self.status_label)
        control_layout.addStretch(1)

        left_panel = QWidget()
        left_panel.setLayout(control_layout)
        left_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        left_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        left_scroll.setWidget(left_panel)
        left_scroll.setMinimumWidth(430)

        self.tabs = QTabWidget()
        self.tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.tabs.addTab(self.field_canvas, "Field")
        self.tabs.addTab(self.spy_canvas, "Matrix Spy")

        central = QWidget()
        main_layout = QHBoxLayout()
        main_layout.addWidget(left_scroll, 0)
        main_layout.addWidget(self.tabs, 1)
        central.setLayout(main_layout)
        self.setCentralWidget(central)

        self.update_solver_controls()
        self.update_plot()

    def collect_boundary_conditions(self):
        return {
            side: self.boundary_controls[side].get_boundary_spec()
            for side in BOUNDARY_SIDES
        }

    def update_plot(self):
        try:
            self.stop_requested = False
            self.is_running = True
            self.solve_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            nx = self.nx_spin.value()
            ny = self.ny_spin.value()
            boundary_conditions = self.collect_boundary_conditions()
            solver = self.solver_combo.currentText()
            maxiter = self.maxiter_spin.value()
            rtol = self.parse_float(self.rtol_edit, "Relative tol")
            restart = self.restart_spin.value()
            kappa_value = self.parse_float(self.kappa_edit, "Kappa")
            dt = self.parse_float(self.dt_edit, "dt")
            total_time = self.parse_float(self.total_time_edit, "Total time")
            snapshot_every = self.snapshot_every_spin.value()

            u_cell, _, step_matrix, _, _, _, solver_meta, timing, history = run_implicit_transient(
                nx=nx,
                ny=ny,
                total_time=total_time,
                dt=dt,
                boundary_conditions=boundary_conditions,
                kappa_value=kappa_value,
                solver=solver,
                maxiter=maxiter,
                rtol=rtol,
                restart=restart,
                snapshot_every=snapshot_every,
                progress_callback=self.on_progress,
            )

            visualize_start = perf_counter()
            self.history_fields = history["fields"]
            self.history_times = history["times"]
            self.latest_u_nodes_history = [
                interpolate_cell_to_mother_nodes(
                    field,
                    boundary_conditions=boundary_conditions,
                    kappa_value=kappa_value,
                )
                for field in self.history_fields
            ]
            self.latest_step_matrix = step_matrix
            self.latest_nx = nx
            self.latest_ny = ny

            self.populate_snapshot_selector()
            self.refresh_current_snapshot_view()
            self.draw_matrix_spy(step_matrix)
            visualize_time = perf_counter() - visualize_start

            summary_lines = [
                f"Solver: {solver_meta['solver']}",
                f"Iterations (last / total): {solver_meta['iterations']} / {solver_meta['total_iterations']}",
                f"Steps: {solver_meta['nsteps']}",
                f"Snapshots stored: {solver_meta['snapshot_count']}",
                f"Kappa: {kappa_value:.6g}",
                f"dt used: {solver_meta['dt_used']:.6e}",
                f"Final time: {solver_meta['final_time']:.6e}",
                f"Residual norm: {solver_meta['residual_norm']:.6e}",
                f"Relative residual: {solver_meta['relative_residual_norm']:.6e}",
                f"Assemble: {timing['assemble_time'] * 1000.0:.2f} ms",
                f"Solve: {timing['solve_time'] * 1000.0:.2f} ms",
                f"Visualize: {visualize_time * 1000.0:.2f} ms",
                "Flux convention: positive flux means heat enters the domain.",
            ]
            if not solver_meta["converged"]:
                summary_lines.insert(1, f"Warning: solver info={solver_meta['info']}")
            self.status_label.setText(
                "\n".join(summary_lines)
            )
            if not solver_meta["converged"]:
                detail_lines = [
                    f"Solver: {solver_meta['solver']}",
                    f"info: {solver_meta['info']}",
                    f"iterations (last / total): {solver_meta['iterations']} / {solver_meta['total_iterations']}",
                    f"steps: {solver_meta['nsteps']}",
                    f"snapshots stored: {solver_meta['snapshot_count']}",
                    f"kappa: {kappa_value:.6g}",
                    f"dt used: {solver_meta['dt_used']:.6e}",
                    f"final time: {solver_meta['final_time']:.6e}",
                    f"requested rtol: {solver_meta['rtol']}",
                    f"maxiter: {solver_meta['maxiter']}",
                    f"restart: {solver_meta['restart']}",
                    f"residual norm: {solver_meta['residual_norm']:.6e}",
                    f"relative residual: {solver_meta['relative_residual_norm']:.6e}",
                ]
                QMessageBox.warning(self, "Solver Warning", "\n".join(detail_lines))
        except TransientSolveStopped as exc:
            self.status_label.setText(str(exc))
        except Exception as exc:
            self.status_label.setText(f"Error: {exc}")
            QMessageBox.critical(self, "Solve Error", str(exc))
        finally:
            self.is_running = False
            self.solve_button.setEnabled(True)
            self.stop_button.setEnabled(False)

    def on_progress(self, step_number: int, nsteps: int, current_time: float):
        if nsteps <= 0:
            message = "Preparing transient solve..."
        else:
            message = (
                f"Running implicit solve: step {step_number}/{nsteps}, "
                f"t = {current_time:.6e}"
            )
        self.status_label.setText(message)
        QApplication.processEvents()
        return self.stop_requested

    def request_stop(self):
        if self.is_running:
            self.stop_requested = True
            self.status_label.setText("Stop requested. Waiting for current step to finish...")

    def update_solver_controls(self):
        solver = self.solver_combo.currentText()
        is_direct = solver == "spsolve"
        is_gmres = solver == "gmres"
        self.maxiter_spin.setEnabled(not is_direct)
        self.rtol_edit.setEnabled(not is_direct)
        self.restart_spin.setEnabled(is_gmres)

    def update_recommended_dt(self):
        try:
            nx = self.nx_spin.value()
            ny = self.ny_spin.value()
            kappa_value = self.parse_float(self.kappa_edit, "Kappa")
            cfl_value = self.parse_float(self.cfl_edit, "CFL")
            total_time = self.parse_float(self.total_time_edit, "Total time")
            snapshot_every = self.snapshot_every_spin.value()
            dt_value = recommend_dt(nx=nx, ny=ny, kappa_value=kappa_value, cfl_value=cfl_value)
            self.dt_edit.setText(f"{dt_value:.6e}")
            estimated_steps = max(1, int(np.ceil(total_time / dt_value))) if total_time > 0.0 else 0
            estimated_snapshots = 1 if estimated_steps == 0 else 1 + (estimated_steps // snapshot_every)
            if estimated_steps > 0 and estimated_steps % snapshot_every != 0:
                estimated_snapshots += 1
            self.recommendation_label.setText(
                f"Recommended dt = {dt_value:.6e}\n"
                f"Estimated steps = {estimated_steps}\n"
                f"Snapshot every {snapshot_every} step(s) -> about {estimated_snapshots} stored frames"
            )
        except Exception as exc:
            self.status_label.setText(f"Error: {exc}")
            QMessageBox.critical(self, "dt Recommendation Error", str(exc))

    @staticmethod
    def parse_float(widget: QLineEdit, label: str) -> float:
        text = widget.text().strip()
        if not text:
            raise ValueError(f"{label} cannot be empty")
        value = float(text)
        return value

    def draw_field(
        self,
        u_cell,
        u_nodes,
        nx: int,
        ny: int,
        mode: str,
        show_values: bool,
        tick_count: int,
        show_grid: bool,
    ):
        fig = self.field_canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        self.field_canvas.axes = ax

        if mode == "Cell-centered imshow":
            image = ax.imshow(
                u_cell,
                origin="lower",
                extent=[0.0, 1.0, 0.0, 1.0],
                interpolation="none",
                aspect="equal",
                cmap="viridis",
            )
            x_coords = np.linspace(0.5 / (nx - 1), 1.0 - 0.5 / (nx - 1), nx - 1)
            y_coords = np.linspace(0.5 / (ny - 1), 1.0 - 0.5 / (ny - 1), ny - 1)
            if show_values:
                for i, y in enumerate(y_coords):
                    for j, x in enumerate(x_coords):
                        ax.text(x, y, f"{u_cell[i, j]:.3f}", ha="center", va="center", color="black", fontsize=9)
            ax.set_title("Cell-centered temperature (imshow)")
            cbar_label = "u at cell centers"
        else:
            image = ax.imshow(
                u_nodes,
                origin="lower",
                extent=[0.0, 1.0, 0.0, 1.0],
                interpolation="none",
                aspect="equal",
                cmap="plasma",
            )
            x_coords = np.linspace(0.0, 1.0, nx)
            y_coords = np.linspace(0.0, 1.0, ny)
            if show_values:
                for i, y in enumerate(y_coords):
                    for j, x in enumerate(x_coords):
                        ax.text(x, y, f"{u_nodes[i, j]:.3f}", ha="center", va="center", color="black", fontsize=8)
            ax.set_title("Interpolated mother-node temperature (imshow)")
            cbar_label = "u at mother nodes"

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal")
        ax.set_xticks(np.linspace(0.0, 1.0, tick_count))
        ax.set_yticks(np.linspace(0.0, 1.0, tick_count))
        ax.grid(show_grid, color="#d0d7e2", linewidth=0.8, alpha=0.8)

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label(cbar_label)
        current_time = self.get_current_snapshot_time()
        ax.text(
            0.03,
            0.97,
            f"t = {current_time:.6e}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            color="black",
            fontsize=10,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#666666", alpha=0.9),
        )
        fig.tight_layout()
        self.field_canvas.draw_idle()

    def populate_snapshot_selector(self):
        self.snapshot_combo.blockSignals(True)
        self.snapshot_combo.clear()
        for idx, tval in enumerate(self.history_times):
            self.snapshot_combo.addItem(f"{idx}: t = {tval:.6e}")
        if self.history_times:
            self.snapshot_combo.setCurrentIndex(len(self.history_times) - 1)
        self.snapshot_combo.blockSignals(False)
        self.current_time_label.setText(f"Current snapshot time: t = {self.get_current_snapshot_time():.6e}")

    def get_current_snapshot_time(self):
        idx = self.snapshot_combo.currentIndex()
        if idx < 0 or idx >= len(self.history_times):
            return 0.0
        return self.history_times[idx]

    def refresh_current_snapshot_view(self):
        if not self.history_fields:
            return
        idx = self.snapshot_combo.currentIndex()
        if idx < 0 or idx >= len(self.history_fields):
            idx = len(self.history_fields) - 1
        self.current_time_label.setText(f"Current snapshot time: t = {self.history_times[idx]:.6e}")
        self.draw_field(
            u_cell=self.history_fields[idx],
            u_nodes=self.latest_u_nodes_history[idx],
            nx=self.latest_nx,
            ny=self.latest_ny,
            mode=self.view_combo.currentText(),
            show_values=self.show_values_checkbox.isChecked(),
            tick_count=self.tick_count_spin.value(),
            show_grid=self.show_grid_checkbox.isChecked(),
        )

    def draw_matrix_spy(self, A):
        fig = self.spy_canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        self.spy_canvas.axes = ax
        ax.spy(A, markersize=5, color="#1f4e79")
        ax.set_title("Sparse Matrix Spy")
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        fig.tight_layout()
        self.spy_canvas.draw_idle()


def main():
    if QT_BINDING is None:
        raise ImportError(
            "No Qt binding found. Install one of: pyside6, pyqt6, pyqt5.\n"
            "On macOS, the simplest is usually: pip install pyside6"
        )

    app = QApplication(sys.argv)
    window = FDMViewer()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
