"""Opt-in synthetic load test. Run from the root with PYTHONPATH=. python tests/loading_stress.py.

Requires substantial RAM and about 1.8 GB of temporary storage. No experimental inputs.
"""

from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from test_loading import layout
from test_window_sensitivity import synthetic_files

from analysis.dead_time_diagnostics import DeadTimeConfig, dead_time_report, save_report
from analysis.pair_timing import CrossPorts, PairConfig, pair_report
from analysis.pixel_recovery import pixel_report
from analysis.spot_stability import SpotConfig
from core.reconstruction import process_dataset
from core.t3p_reader import T3P_RECORD_DTYPE


def generate(root):
    xml, paths = synthetic_files(root, nfiles=3)
    n = 36_000_000
    raw = np.zeros(n, dtype=T3P_RECORD_DTYPE)
    x, y = np.array([[10, 10], [20, 20], [300, 10], [30, 30], [400, 50], [10, 10]]).T
    raw["matrixIdx"] = np.tile(np.where(x < 256, x * 256 + 255 - y, 65536 + (511 - x) * 256 + y), n // 6)
    raw["overflow"] = raw["matrixIdx"] // 65536
    # A repeating 50 µs pattern. The P2,P5 events differ by 50 ns
    # and straddle a fixed 100 ns boundary in every repetition.
    ticks = (np.arange(n) // 6) * 2000 + np.tile([10, 310, 312, 910, 1210, 1510], n // 6)
    raw["toa"] = ticks % (1 << 28)
    raw["tot"] = np.tile([19, 20, 21, 22, 23, 24], n // 6)
    for j, path in enumerate(paths):
        raw.tofile(path)
        Path(path + ".info").write_text(
            f'"Start time" (\nnumber\n{1000 + j * 310}\n"Acq time" (\nnumber\n300\n"Threshold" (\nnumber\n5\n'
        )
    return xml, paths


def run(root):
    start = perf_counter()

    def mark(name):
        print(f"{perf_counter() - start:.2f} s elapsed · {name}", flush=True)

    xml, paths = generate(root)
    mark("generated")
    data = process_dataset(str(root), str(xml), 185.0, 250.0, cpu_workers=1, selected_files=paths)
    assert len(data.toa_s) == 108_000_000
    mark("reconstructed")
    pairs = pair_report(
        data, PairConfig(0, 900, 13, 32), rois=layout(), cross=CrossPorts(window_ns=100.0, rate_block_s=1.0)
    )
    assert pairs["companions"]["centered"]["pairs"] == 18_000_000
    assert pairs["companions"]["fixed"]["pairs"] == 0
    assert pairs["output_ratio"]["D"] == 1.0
    assert pairs["series"][0]["measured"][672] == 18_000_000
    mark("signed +50 ns and fixed boundary checks passed")
    cfg = DeadTimeConfig(0, 900)
    report = dead_time_report(data, cfg, layout(), spots=SpotConfig(13, 32, margin=2, segment_s=1.0))
    region = report["spots"]["regions"]["P1"]
    assert region["hits"] == 36_000_000 and len(region["segments"]) == 900
    mark("spots")
    pixel = pixel_report(data, cfg, 10, 10, segment_s=1.0, supplied_hz=1e4, rois=layout())
    assert pixel["hits"] == region["hits"] and pixel["gap_stats"]["gaps"] == 35_999_997
    assert pixel["gap_stats"]["p50"] == 37_500.0
    assert np.isclose(pixel["busy_fraction"], region["pixels"][0]["busy_fraction"])
    mark("pixel")
    save_report(root / "spots.json", report)
    mark("spot export")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder))
