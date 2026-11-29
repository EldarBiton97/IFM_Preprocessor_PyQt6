"""Launch the modular Timepix3 IFM preprocessor with a PyQt6 interface.

From the project folder:

    python -m pip install -r requirements.txt
    python main.py

Optionally limit parallel clustering workers:

    python main.py --cpu-workers 8
"""

from __future__ import annotations

import argparse
import sys

from PyQt6.QtWidgets import QApplication

from ui.main_window import MainWindow


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="IFM photon-event preprocessor (PyQt6)")
    parser.add_argument("--cpu-workers", type=int, default=None,
                        help="CPU worker budget (default: available physical cores)")
    args = parser.parse_args(argv)
    if args.cpu_workers is not None and args.cpu_workers < 1:
        parser.error("--cpu-workers must be at least one")

    app = QApplication(sys.argv if argv is None else [sys.argv[0], *argv])
    app.setApplicationName("IFM Preprocessor")
    window = MainWindow(cpu_workers=args.cpu_workers)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
