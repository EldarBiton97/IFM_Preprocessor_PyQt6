"""Editable Matplotlib figure embedded in a scrollable Qt view."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtCore import QPoint, QSignalBlocker, Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ui.figure_style import (
    series_key,
    plot_defaults,
    plot_axis_defaults,
    plot_apply_style,
    plot_subplot_axes,
)


class SafeNavigationToolbar(NavigationToolbar2QT):
    # The subplot dialog calls subplots_adjust/tight_layout, incompatible
    # with constrained-layout figures that already contain colorbars.
    toolitems = tuple(
        item
        for item in NavigationToolbar2QT.toolitems
        if item[3] not in ("configure_subplots", "edit_parameters")
    )

    def configure_subplots(self):
        # Also guard direct calls from integrations or future shortcuts.
        return

    def save_figure(self, *args):
        # Use the same export dimensions/DPI as the application's Save button.
        self.parent().save_dialog()


class PlotSettingsDialog(QDialog):
    """Independent settings window with a reversible live preview."""

    def __init__(self, plot):
        # A parented dialog can be attached to the main window by the compositor.
        super().__init__(None, Qt.WindowType.Window)
        self.plot = plot
        self.original = deepcopy(plot.settings)
        self.settings = deepcopy(plot.settings)
        self.setWindowTitle("Plot settings")
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(150)
        self.preview_timer.timeout.connect(self.preview)
        self.finished.connect(self.preview_timer.stop)

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)
        self.populate()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults
        )
        buttons.accepted.connect(self.confirm)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            self.reset_all
        )
        layout.addWidget(buttons)

    def populate(self):
        plot = self.plot
        tab = self.tabs.currentIndex()
        while self.tabs.count():
            page = self.tabs.widget(0)
            self.tabs.removeTab(0)
            page.deleteLater()
        self.readers = []
        self.colorbar_widgets = []
        f = self.page("Figure / layout")
        s = self.settings
        width = self.number(f, s, "width", "Figure width (inches)", 2, 40, 2)
        height = self.number(f, s, "height", "Figure height (inches)", 2, 40, 2)
        fixed = self.check(f, s, "fixed_canvas", "Use these dimensions on screen (scrollable)")
        # Changing either dimension should visibly resize the figure by default.
        # The user can explicitly uncheck the option to keep fit-to-window.
        width.valueChanged.connect(lambda _: fixed.setChecked(True))
        height.valueChanged.connect(lambda _: fixed.setChecked(True))
        hint = QLabel(
            "Changing width or height enables fixed-size display automatically. "
            "Uncheck to fit the available window instead. Export always uses "
            "the specified inches and export DPI."
        )
        hint.setWordWrap(True)
        f.addRow(hint)
        if s["order"] and len(s["order"].split(",")) != len(plot.data_axes):
            s["order"] = ""
        if len(plot.data_axes) > 1:
            self.number(
                f, s, "columns", "Subplot columns (0 = original)", 0, max(4, len(plot.data_axes)), 0
            )
            self.entry(f, s, "order", "Panel order (e.g. 3,1,4,2; blank = original)")
        self.override(
            f,
            s,
            "figure_title",
            "Figure title",
            plot.fig._suptitle.get_text() if plot.fig._suptitle else "",
        )
        for key, (label, _) in plot.label_options.items():
            self.check(f, s, key, label)
        for key, label in [
            ("w_pad", "Horizontal padding (inches)"),
            ("h_pad", "Vertical padding (inches)"),
        ]:
            self.number(f, s, key, label, 0, 2, 3)
        for key, label in [
            ("wspace", "Horizontal subplot spacing (fraction)"),
            ("hspace", "Vertical subplot spacing (fraction)"),
            ("left", "Left margin (fraction)"),
            ("right", "Right margin (fraction)"),
            ("bottom", "Bottom margin (fraction)"),
            ("top", "Top margin (fraction)"),
        ]:
            self.number(f, s, key, label, 0, 0.45, 3)
        self.entry(f, s, "figure_color", "Figure background color (blank = white)")
        self.entry(f, s, "axes_color", "Axes background color (blank = original)")
        f = self.page("Fonts / export")
        self.entry(f, s, "font_family", "Font family (blank = Matplotlib default)")
        global_fonts = {}
        for key, label in [
            ("figure_title_size", "Figure title"),
            ("title_size", "Panel titles"),
            ("label_size", "Axis labels"),
            ("tick_size", "Tick labels / exponent"),
            ("legend_size", "Legend text / title"),
            ("colorbar_label_size", "Colorbar labels"),
            ("colorbar_tick_size", "Colorbar ticks"),
        ]:
            control = self.number(f, s, key, label + " (pt)", 1, 1000, 1)
            control.setSingleStep(1)
            global_fonts[key] = control
        self.number(f, s, "dpi", "Export DPI (PNG / rasterized artists)", 50, 1200, 0)
        self.check(f, s, "transparent", "Transparent exported background")
        self.check(f, s, "crop", "Tight crop on export (changes output dimensions)")
        for i, ax in enumerate(plot.data_axes):
            cfg = plot_axis_defaults() | s["axes"].get(i, {})
            s["axes"][i] = cfg
            f = self.page("Axes and legend" if len(plot.data_axes) == 1 else f"Panel {i+1}")
            f.addRow(QLabel("Original panel: " + plot.original_titles[i]))
            for key, label, default in [
                ("title", "Panel title", ax.get_title()),
                ("xlabel", "X-axis label", ax.get_xlabel()),
                ("ylabel", "Y-axis label", ax.get_ylabel()),
            ]:
                self.override(f, cfg, key, label, default)
            for d in ("x", "y"):
                self.choice(
                    f, cfg, d + "scale", d.upper() + " scale", ["Auto", "Linear", "Log", "Symlog"]
                )
                limits = getattr(ax, "get_" + d + "lim")()
                self.entry(f, cfg, d + "min", d.upper() + " minimum", f"{limits[0]:.8g}")
                self.entry(f, cfg, d + "max", d.upper() + " maximum", f"{limits[1]:.8g}")
            for key, label, parent_key in [
                ("title_size", "Title", "title_size"),
                ("xlabel_size", "X label", "label_size"),
                ("ylabel_size", "Y label", "label_size"),
                ("xtick_size", "X ticks", "tick_size"),
                ("ytick_size", "Y ticks", "tick_size"),
                ("legend_size", "Legend", "legend_size"),
            ]:
                self.panel_font(f, cfg, key, label, global_fonts[parent_key])
            self.number(f, cfg, "xrotation", "X tick rotation (degrees)", -180, 180, 1)
            self.number(f, cfg, "yrotation", "Y tick rotation (degrees)", -180, 180, 1)
            self.choice(f, cfg, "grid", "Grid", ["Auto", "On", "Off"])
            self.choice(f, cfg, "legend", "Legend visibility", ["Auto", "Show", "Hide"])
            self.choice(
                f,
                cfg,
                "legend_loc",
                "Legend position",
                [
                    "Auto",
                    "upper right",
                    "upper left",
                    "lower left",
                    "lower right",
                    "center left",
                    "center right",
                    "lower center",
                    "upper center",
                    "center",
                ],
            )
            self.override(
                f,
                cfg,
                "legend_title",
                "Legend title",
                ax.get_legend().get_title().get_text() if ax.get_legend() else "",
            )
            self.number(f, cfg, "legend_columns", "Legend columns (0 = original)", 0, 8, 0)
            self.check(f, cfg, "legend_frame", "Legend frame")
            self.number(f, cfg, "legend_alpha", "Legend background opacity", 0, 1, 2)
            self.number(f, cfg, "linewidth", "Line width (0 = original)", 0, 10, 2)
            self.number(f, cfg, "markersize", "Marker size (0 = original)", 0, 30, 2)
            self.number(f, cfg, "alpha", "Artist opacity (−1 = original)", -1, 1, 2)
            if any(image.colorbar is None for image in ax.images):
                self.choice(f, cfg, "image_cmap", "Image color map", ["", *sorted(colormaps)])
            handles, labels = ax.get_legend_handles_labels()
            series = {
                series_key(handle, label): (handle, label) for handle, label in zip(handles, labels)
            }
            for key, (handle, label) in series.items():
                row = cfg["series"].setdefault(key, dict(label=None, color="", visible=True))
                f.addRow(QLabel("Series: " + label))
                self.override(f, row, "label", "Legend label", label)
                self.entry(f, row, "color", "Series color (e.g. #1f77b4)")
                if hasattr(handle, "set_linestyle"):
                    self.choice(f, row, "linestyle", "Line style", ["", "-", "--", "-.", ":"])
                if hasattr(handle, "set_marker"):
                    self.choice(
                        f, row, "marker", "Marker", ["", "none", "o", "s", "^", "v", "+", "x", "."]
                    )
                self.check(f, row, "visible", "Include this entry in legend")
        for i, cb in enumerate(plot.colorbars()):
            cfg = s["colorbars"].setdefault(i, dict(label=None, cmap="", vmin="", vmax=""))
            f = self.page(f"Colorbar {i+1}")
            label_check, label_edit = self.override(
                f, cfg, "label", "Colorbar label", cb.ax.get_ylabel() or cb.ax.get_xlabel()
            )
            from matplotlib.colors import ListedColormap

            binary = isinstance(cb.mappable.cmap, ListedColormap) and cb.mappable.cmap.N == 2
            if binary:
                f.addRow(QLabel("Binary diagnostic map: false/true color mapping is retained."))
                vmin_edit = vmax_edit = None
            else:
                self.choice(f, cfg, "cmap", "Color map", ["", *sorted(colormaps)])
                if i == 0 and plot.colorbar_scales:
                    self.choice(f, s, "color_scale", "Color scale", list(plot.colorbar_scales))
                lo, hi = cb.mappable.get_clim()
                vmin_edit = self.entry(f, cfg, "vmin", "Color minimum", f"{lo:.8g}")
                vmax_edit = self.entry(f, cfg, "vmax", "Color maximum", f"{hi:.8g}")
            self.colorbar_widgets.append((label_check, label_edit, vmin_edit, vmax_edit))
        self.tabs.setCurrentIndex(max(0, min(tab, self.tabs.count() - 1)))

    def page(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        w = QWidget()
        f = QFormLayout(w)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll.setWidget(w)
        self.tabs.addTab(scroll, title)
        return f

    def panel_font(self, form, cfg, key, label, figure_control):
        row = QHBoxLayout()
        size = QDoubleSpinBox()
        size.setDecimals(1)
        size.setRange(figure_control.minimum(), figure_control.maximum())
        size.setValue(cfg[key] or figure_control.value())
        linked = QCheckBox("Use figure size")
        linked.setChecked(not cfg[key])
        row.addWidget(size)
        row.addWidget(linked)
        form.addRow(label + " font (pt)", row)

        def sync():
            if linked.isChecked():
                with QSignalBlocker(size):
                    size.setValue(figure_control.value())

        figure_control.valueChanged.connect(sync)
        linked.toggled.connect(sync)
        size.valueChanged.connect(lambda: linked.setChecked(False))
        linked.toggled.connect(self.schedule_preview)
        size.valueChanged.connect(self.schedule_preview)
        self.readers.append(lambda: cfg.update({key: None if linked.isChecked() else size.value()}))

    def schedule_preview(self):
        self.preview_timer.start()

    def entry(self, f, cfg, key, label, placeholder=""):
        w = QLineEdit(str(cfg.get(key, "")))
        w.setPlaceholderText(placeholder)
        w.textChanged.connect(self.schedule_preview)
        f.addRow(label, w)
        self.readers.append(lambda c=cfg, k=key, w=w: c.__setitem__(k, w.text().strip()))
        return w

    def override(self, f, cfg, key, label, default):
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        check = QCheckBox("Override")
        check.setChecked(cfg.get(key) is not None)
        text = QLineEdit((default if cfg.get(key) is None else cfg[key]).replace("\n", r"\n"))
        text.setEnabled(check.isChecked())
        text.textChanged.connect(self.schedule_preview)
        check.toggled.connect(self.schedule_preview)
        check.toggled.connect(text.setEnabled)
        row.addWidget(check)
        row.addWidget(text, 1)
        f.addRow(label, w)
        self.readers.append(
            lambda c=cfg, k=key, w=text, ch=check: c.__setitem__(
                k, w.text().replace(r"\n", "\n") if ch.isChecked() else None
            )
        )
        return check, text

    def number(self, f, cfg, key, label, lo, hi, decimals):
        w = QDoubleSpinBox() if decimals else QSpinBox()
        if decimals:
            w.setDecimals(decimals)
            w.setSingleStep(0.1 if decimals < 3 else 0.01)
        w.setRange(lo, hi)
        w.setValue(cfg[key] if decimals else int(cfg[key]))
        w.valueChanged.connect(self.schedule_preview)
        f.addRow(label, w)
        self.readers.append(lambda c=cfg, k=key, w=w: c.__setitem__(k, w.value()))
        return w

    def check(self, f, cfg, key, label):
        w = QCheckBox(label)
        w.setChecked(cfg[key])
        w.toggled.connect(self.schedule_preview)
        f.addRow(w)
        self.readers.append(lambda c=cfg, k=key, w=w: c.__setitem__(k, w.isChecked()))
        return w

    def choice(self, f, cfg, key, label, options):
        w = QComboBox()
        w.addItems(options)
        w.setCurrentText(cfg.get(key, options[0]))
        w.currentTextChanged.connect(self.schedule_preview)
        f.addRow(label, w)
        self.readers.append(lambda c=cfg, k=key, w=w: c.__setitem__(k, w.currentText()))
        return w

    def refresh_colorbar_hints(self):
        for (label_check, label_edit, vmin_edit, vmax_edit), cb in zip(
            self.colorbar_widgets, self.plot.colorbars()
        ):
            if not label_check.isChecked():
                default_label = (cb.ax.get_ylabel() or cb.ax.get_xlabel()).replace("\n", r"\n")
                with QSignalBlocker(label_edit):
                    label_edit.setText(default_label)
            if vmin_edit is not None and vmax_edit is not None:
                lo, hi = cb.mappable.get_clim()
                vmin_edit.setPlaceholderText(f"{lo:.8g}")
                vmax_edit.setPlaceholderText(f"{hi:.8g}")

    def reset_all(self):
        if (
            QMessageBox.question(self, "Restore defaults", "Reset all plot settings for this tab?")
            == QMessageBox.StandardButton.Yes
        ):
            self.settings = self.plot.default_settings()
            self.preview_timer.stop()
            self.plot.apply_settings(self.settings)
            self.populate()
            self.error.hide()

    def confirm(self):
        if self.preview():
            self.accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not isinstance(
            self.focusWidget(), QPushButton
        ):
            self.preview()
            event.accept()
            return
        super().keyPressEvent(event)

    def preview(self):
        self.preview_timer.stop()

        from matplotlib.colors import is_color_like

        for read in self.readers:
            read()
        s = self.settings
        try:
            if s["left"] + s["right"] >= 0.85 or s["top"] + s["bottom"] >= 0.85:
                raise ValueError("Margins leave too little space for the plots.")
            if s["order"]:
                order = [int(v.strip()) for v in s["order"].split(",")]
                if sorted(order) != list(range(1, len(self.plot.data_axes) + 1)):
                    raise ValueError("Panel order must contain each current panel number once.")
            if s["fixed_canvas"] and s["width"] * s["height"] * self.plot.fig.dpi**2 > 40_000_000:
                raise ValueError(
                    "On-screen figure exceeds 40 million device pixels. Reduce width or height, or use fit-to-window."
                )
            for col in (
                s["figure_color"],
                s["axes_color"],
                *(item["color"] for a in s["axes"].values() for item in a["series"].values()),
            ):
                if col and not is_color_like(col):
                    raise ValueError(f"Invalid Matplotlib color: {col}")
            for i, cfg in s["axes"].items():
                if i >= len(self.plot.data_axes):
                    continue
                for d in ("x", "y"):
                    lo, hi = cfg[d + "min"], cfg[d + "max"]
                    vals = [float(v) for v in (lo, hi) if v != ""]
                    if not np.isfinite(vals).all() or (len(vals) == 2 and vals[0] >= vals[1]):
                        raise ValueError(f"Panel {i+1}: invalid {d}-axis limits.")
                    actual = (
                        self.plot.data_axes[i].get_xscale()
                        if d == "x"
                        else self.plot.data_axes[i].get_yscale()
                    )
                    if (
                        cfg[d + "scale"] == "Log" or cfg[d + "scale"] == "Auto" and actual == "log"
                    ) and any(v <= 0 for v in vals):
                        raise ValueError(f"Panel {i+1}: log limits must be positive.")
            from matplotlib.colors import LogNorm

            colorbars = self.plot.colorbars()
            for i, cfg in s["colorbars"].items():
                vals = [float(cfg[k]) for k in ("vmin", "vmax") if cfg.get(k, "") != ""]
                if not np.isfinite(vals).all() or (len(vals) == 2 and vals[0] >= vals[1]):
                    raise ValueError(f"Colorbar {i+1}: invalid color limits.")
                if i == 0 and self.plot.colorbar_scales:
                    is_log = s.get("color_scale") == "Log"
                else:
                    is_log = i < len(colorbars) and isinstance(colorbars[i].norm, LogNorm)
                if is_log and any(v <= 0 for v in vals):
                    raise ValueError(f"Colorbar {i+1}: log color limits must be positive.")
            self.plot.apply_settings(s)
        except (ValueError, RuntimeError, TypeError, IndexError) as exc:
            self.error.setText(str(exc))
            self.error.show()
            return False
        self.refresh_colorbar_hints()
        self.error.hide()
        return True


class PlotWidget(QWidget):
    def __init__(
        self,
        figsize=(10, 7),
        redraw=None,
        parent=None,
        *,
        label_options=None,
        colorbar_scales=None,
    ):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.label_options = label_options or {}
        self.colorbar_scales = tuple(colorbar_scales) if colorbar_scales else ()
        self.figsize = figsize
        self.view_settings = {}
        self.view_key = None
        self.editor = None
        self.editor_geometry = None
        self.settings = self.default_settings()
        self.data_axes = []
        self.original_titles = []
        self.redraw = redraw
        self.fig = Figure(figsize=figsize, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = SafeNavigationToolbar(self.canvas, self)
        toolbar_row = QHBoxLayout()
        layout.addLayout(toolbar_row)
        toolbar_row.addWidget(self.toolbar, 1)
        self.size_label = QLabel("Fit to window")
        toolbar_row.addWidget(self.size_label)
        self.settings_button = QPushButton("Plot settings…")
        self.settings_button.setEnabled(False)
        self.settings_button.clicked.connect(self.edit_settings)
        toolbar_row.addWidget(self.settings_button)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setWidget(self.canvas)
        layout.addWidget(self.scroll, 1)

    def default_settings(self):
        settings = plot_defaults()
        settings.update(width=self.figsize[0], height=self.figsize[1])
        settings.update({key: default for key, (_, default) in self.label_options.items()})
        if self.colorbar_scales:
            settings["color_scale"] = self.colorbar_scales[0]
        return settings

    def select_view(self, key):
        if key != self.view_key:
            if self.editor is not None:
                self.editor.accept()
            self.view_settings[self.view_key] = self.settings
            self.settings = self.view_settings.pop(key, self.default_settings())
            self.view_key = key

    def axes(self, nrows=2, ncols=2):
        self.data_axes = list(plot_subplot_axes(self.fig, self.settings, nrows, ncols))
        return self.data_axes

    def colorbars(self):
        return [a._colorbar for a in self.fig.axes if getattr(a, "_colorbar", None) is not None]

    def size_canvas(self):
        s = self.settings
        if s["fixed_canvas"]:
            # Qt widget sizes are logical pixels; figure.dpi includes device scaling.
            dpi = self.fig.dpi / (self.canvas.device_pixel_ratio or 1)
            w, h = round(s["width"] * dpi), round(s["height"] * dpi)
            self.scroll.setWidgetResizable(False)
            self.canvas.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            self.canvas.setFixedSize(w, h)
            self.canvas.resize(w, h)
            self.size_label.setText(f"{s['width']:g} × {s['height']:g} in | fixed")
        else:
            self.canvas.setMinimumSize(0, 0)
            self.canvas.setMaximumSize(16777215, 16777215)
            self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self.scroll.setWidgetResizable(True)
            self.size_label.setText("Fit to window")
        self.canvas.updateGeometry()
        self.scroll.updateGeometry()

    def done(self):
        self.original_titles = [ax.get_title() for ax in self.data_axes]
        notices = plot_apply_style(self.fig, self.data_axes, self.settings)
        self.size_canvas()
        self.toolbar.update()
        self.settings_button.setEnabled(bool(self.data_axes))
        self.canvas.draw_idle()
        if notices:
            self.settings_button.setToolTip("\n".join(notices))
            if hasattr(self.window(), "statusBar"):
                self.window().statusBar().showMessage(" | ".join(notices))
        else:
            self.settings_button.setToolTip("Customize this plot")

    def apply_settings(self, settings):
        if settings == self.settings:
            return
        previous = self.settings
        self.settings = deepcopy(settings)
        try:
            self.redraw()
            self.canvas.draw()
        except (ValueError, RuntimeError, TypeError, IndexError):
            self.settings = previous
            self.redraw()
            raise

    def edit_settings(self):
        if not self.data_axes or self.redraw is None:
            return
        if self.editor is None:
            self.editor = PlotSettingsDialog(self)
            self.editor.finished.connect(self.editor_finished)
            self.destroyed.connect(self.editor.deleteLater)
            if self.editor_geometry is None:
                viewport = self.scroll.viewport()
                bounds = self.screen().availableGeometry()
                left = viewport.mapToGlobal(QPoint(0, 0))
                right = left.x() + viewport.width()
                left_space = left.x() - bounds.left()
                right_space = bounds.right() - right
                width = min(bounds.width(), max(470, min(710, max(left_space, right_space))))
                height = min(760, bounds.height() - 50)
                self.editor.resize(width, height)
                x = left.x() - width - 8 if left_space >= right_space else right + 8
                self.editor.move(
                    max(bounds.left(), min(x, bounds.right() - width)),
                    max(bounds.top(), min(left.y(), bounds.bottom() - height - 30)),
                )
            else:
                self.editor.restoreGeometry(self.editor_geometry)
        if self.editor.isMinimized():
            self.editor.showNormal()
        else:
            self.editor.show()
        self.editor.raise_()
        self.editor.activateWindow()

    def editor_finished(self, result):
        dialog = self.editor
        self.editor = None
        self.editor_geometry = dialog.saveGeometry()
        dialog.deleteLater()
        if result == QDialog.DialogCode.Rejected:
            self.apply_settings(dialog.original)

    def hideEvent(self, event):
        # A shared canvas may be about to show another diagnostic or acquisition.
        if self.editor is not None:
            self.editor.accept()
        super().hideEvent(event)

    def save_dialog(self, *_):
        if not self.data_axes:
            return
        formats = self.canvas.get_supported_filetypes_grouped()
        filters = [
            f"{name} ({' '.join('*.' + ext for ext in extensions)})"
            for name, extensions in formats.items()
        ]
        png_filter = next(item for item in filters if "*.png" in item)
        p, selected = QFileDialog.getSaveFileName(
            self, "Save plot", "plot.png", ";;".join(filters), png_filter
        )
        if not p:
            return
        try:
            if not Path(p).suffix and "*." in selected:
                p += "." + selected.split("*.", 1)[1].split(")")[0].split()[0]
            self.save(p)
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def save(self, path):
        s = self.settings
        old = self.fig.get_size_inches().copy()
        # Export safety is independent of on-screen figure sizing.
        if s["width"] * s["height"] * s["dpi"] ** 2 > 40_000_000:
            raise ValueError(
                "Export exceeds 40 million pixels. Reduce width, height or export DPI."
            )
        try:
            self.fig.set_size_inches(s["width"], s["height"], forward=False)
            self.fig.savefig(
                path,
                dpi=s["dpi"],
                transparent=s["transparent"],
                bbox_inches="tight" if s["crop"] else None,
            )
        finally:
            self.fig.set_size_inches(old, forward=False)
            self.canvas.draw_idle()
