"""Small common controls for cached diagnostic plots and numerical exports."""

import csv
from pathlib import Path

from PyQt6.QtWidgets import QFileDialog, QLineEdit, QPlainTextEdit

from data_export.diagnostics_export import save_report


def fields(form, specs, changed):
    values = {}
    for key, label, default in specs:
        edit = QLineEdit(default)
        form.addRow(label, edit)
        edit.textChanged.connect(changed)
        values[key] = edit
    return values


def summary_box():
    box = QPlainTextEdit()
    box.setReadOnly(True)
    box.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
    return box


def number(x):
    return "n/a" if x is None else f"{x:.8g}"


def export_table(parent, runner, default, report, table=None):
    """table(report) yields a header followed by data rows in the worker."""
    if report is None:
        return
    filters = "JSON (*.json)" + (";;CSV (*.csv)" if table else "")
    path, kind = QFileDialog.getSaveFileName(parent, "Export diagnostic", default, filters)
    if not path:
        return
    suffix = ".csv" if "csv" in kind else ".json"
    if not path.lower().endswith(suffix):
        path += suffix

    def work(progress):
        if suffix == ".json":
            return save_report(path, report)
        with Path(path).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(table(report))
        return path

    def saved(name):
        if hasattr(parent.window(), "statusBar"):
            parent.window().statusBar().showMessage(f"Saved {name}")

    runner(work, saved, "Saving diagnostic…")
