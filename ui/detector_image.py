"""Detector Image controls. The reconstructed QC map stays owned by MainWindow."""

from pathlib import Path
from threading import Event

from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from analysis.raw_image import matching_image, raw_detector_image
from ui.plots import IMAGE_SCALES, IMAGE_SCALE_LINEAR, IMAGE_SCALE_LOG, PlotPanel


class DetectorImagePanel(PlotPanel):
    def __init__(self, runner, dead_time):
        super().__init__("image")
        self.runner = runner
        self.dead_time = dead_time
        self.photon_options = self.label_options
        self.data = self.rois = self.interval = self.result = self.stop = None
        self.busy = False

        row = QHBoxLayout()
        self.population = QComboBox()
        self.population.addItems(("Reconstructed photon events", "Raw physical pixel hits"))
        self.overlay = QComboBox()
        self.overlay.addItems(("No ROI overlay", "Object Out ROIs", "Object In ROIs"))
        self.overlay.setEnabled(False)
        row.addWidget(self.population)
        row.addWidget(self.overlay)
        row.addStretch()
        self.layout().insertLayout(0, row)

        self.controls = QWidget()
        raw = QHBoxLayout(self.controls)
        raw.setContentsMargins(0, 0, 0, 0)
        self.acq = QComboBox()
        self.acq.setMinimumContentsLength(14)
        self.acq.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.quantity = QComboBox()
        self.quantity.addItems(("Raw counts", "Raw rate (hits/s)"))
        self.run = QPushButton("Calculate raw image")
        self.cancel = QPushButton("Cancel")
        for w in (self.acq, self.quantity, self.run, self.cancel):
            raw.addWidget(w)
        self.layout().insertWidget(1, self.controls)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.layout().insertWidget(2, self.status)
        self.controls.hide()
        self.status.hide()

        self.population.currentIndexChanged.connect(self.change_population)
        self.acq.currentIndexChanged.connect(self.change_acquisition)
        self.quantity.currentIndexChanged.connect(self.change_view)
        self.overlay.currentIndexChanged.connect(lambda: self.redraw())
        self.run.clicked.connect(self.calculate)
        self.cancel.clicked.connect(self.request_stop)
        self.refresh()

    def set_data(self, data):
        self.data = data
        self.interval = self.result = None
        self.acq.blockSignals(True)
        self.acq.clear()
        self.acq.addItem("All acquisitions", None)
        if data is not None:
            for i, path in enumerate(data.t3p_files):
                self.acq.addItem(Path(path).name, i)
        self.acq.blockSignals(False)
        self.population.setCurrentIndex(0)
        self.refresh()

    def set_rois(self, rois):
        self.rois = rois
        self.overlay.setEnabled(rois is not None)
        if self.overlay.currentIndex():
            self.overlay.setCurrentIndex(0)

    def set_busy(self, busy):
        self.busy = busy
        if not busy:
            self.stop = None
        self.refresh()
        # A matching report may have finished while this tab showed the placeholder.
        if (
            not busy
            and self.interval
            and self.population.currentIndex()
            and self.result is None
            and self.dead_time().report is not None
        ):
            self.redraw()

    def refresh(self):
        self.population.setEnabled(self.interval is not None and not self.busy)
        self.acq.setEnabled(not self.busy)
        self.run.setEnabled(self.interval is not None and not self.busy)
        self.cancel.setEnabled(self.stop is not None and not self.stop.is_set())

    def change_population(self):
        raw = bool(self.population.currentIndex())
        self.controls.setVisible(raw)
        self.status.setVisible(raw)
        self.change_view()

    def change_view(self):
        raw = self.population.currentIndex()
        # Keep unit-specific overrides, color limits and titles out of the other views.
        self.label_options = {} if raw else self.photon_options
        self.colorbar_scales = (IMAGE_SCALE_LINEAR, IMAGE_SCALE_LOG) if raw else IMAGE_SCALES
        self.select_view(self.quantity.currentText() if raw else None)
        self.redraw()

    def change_acquisition(self):
        self.result = None
        self.redraw()

    def acquisitions(self):
        index = self.acq.currentData()
        return None if index is None else (index,)

    def calculate(self):
        if self.busy or self.interval is None:
            return
        data, interval, ids = self.data, self.interval, self.acquisitions()
        self.stop = stop = Event()

        def work(progress):
            try:
                return raw_detector_image(data, *interval, ids, progress, stop.is_set)
            except InterruptedError:
                return None

        self.runner(work, self.finished, "Reading and sorting raw hits for Detector image…")

    def request_stop(self):
        if self.stop:
            self.stop.set()
            self.cancel.setEnabled(False)
            self.window().statusBar().showMessage("Cancelling after the current read, sort or count block…")

    def finished(self, result):
        if result is None or (self.stop and self.stop.is_set()):
            self.window().statusBar().showMessage("Raw image calculation cancelled")
            return
        self.result = result
        self.source = "Raw scan"
        self.redraw()
        self.window().statusBar().showMessage("Raw detector image ready")

    def render(self, qc, data, context, shown_curves, style, log_energy_counts=False):
        interval = context["start_s"], context["end_s"]
        if interval != self.interval:
            self.interval, self.result = interval, None
            self.refresh()
        boxes = self.rois.sets[self.overlay.currentIndex() - 1] if self.overlay.currentIndex() else ()
        if not self.population.currentIndex():
            return super().render(qc, data, context, shown_curves, style, roi_boxes=boxes)

        message = f"Raw hits · no energy cut · [{interval[0]:.12g}, {interval[1]:.12g}) s"
        if self.result is None:
            dead = self.dead_time()
            if dead.data is data:
                self.result = matching_image(data, *interval, self.acquisitions(), dead.report)
                self.source = "Dead Time preview map"
        r = self.result
        self.run.setText("Reread raw image" if r else "Calculate raw image")
        self.quantity.model().item(1).setEnabled(bool(r and not r.rate_unavailable))
        if r is None:
            if self.editor is not None:
                self.editor.accept()
            self.status.setText(message)
            ax = self.axes(1, 1)[0]
            ax.text(
                0.5,
                0.5,
                "Choose acquisitions and calculate the raw image.",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
            ax.set_axis_off()
            self.done()
            self.settings_button.setEnabled(False)
            return
        message += f" · {self.source} · {r.counts.sum():,} hits"
        if r.rate_unavailable:
            message += " · Rate unavailable. " + r.rate_unavailable
            if self.quantity.currentIndex():
                self.quantity.setCurrentIndex(0)
                return
        else:
            message += f" · {r.exposure_s:.12g} s active"
        self.status.setText(message)
        rate = self.quantity.currentIndex() == 1
        label = "Raw hit rate (hits/s per pixel)" if rate else "Raw counts (hits per pixel)"
        values = r.rate_hz if rate else r.counts
        # Adapt the [y,x] diagnostic map to the plotting interface without writing to QC.
        title = f"{label} · {self.acq.currentText()} · no energy cut"
        super().render(
            {"hit_map": values.T},
            data,
            context,
            shown_curves,
            dict(style, title=title),
            raw_label=label,
            roi_boxes=boxes,
        )
