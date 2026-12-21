"""Aggregate diagnostic exports, independent of the production HDF5 writer."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile

from data_export.diagnostics_export import json_value, save_report

COLUMNS = ("measured", "density_per_ns", "expected", "observed_over_expected")


def save_pairs(path, report):
    """Strict JSON or a tidy CSV with one JSON metadata comment."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return save_report(path, report)
    if path.suffix.lower() != ".csv":
        raise ValueError("Choose .json or .csv for the aggregate pair report.")
    metadata = {k: v for k, v in report.items() if k not in ("series", "edges_ns")}
    metadata["series"] = [{k: v for k, v in row.items() if k not in COLUMNS}
                          for row in report["series"]]
    edges = report["edges_ns"]
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, prefix=path.name + ".",
                                         suffix=".partial", delete=False) as f:
            tmp = f.name
            f.write("# " + json.dumps(metadata, default=json_value, allow_nan=False,
                                       ensure_ascii=False) + "\n")
            writer = csv.writer(f)
            writer.writerow(("series", "left_ns", "right_ns", *COLUMNS))
            for row in report["series"]:
                if row["measured"] is None:
                    continue
                for k, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                    writer.writerow((row["name"], left, right,
                                     *(row[c][k] if row[c] is not None else None for c in COLUMNS)))
        os.replace(tmp, path)
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
    return str(path)
