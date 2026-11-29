"""Keep slow reconstruction and HDF5 export off the PyQt6 event loop.

The worker passes progress messages across Qt signals. It never touches a Qt
widget or modifies the original scientific reconstruction functions.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot


class BackgroundTask(QObject):
    progress = pyqtSignal(str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, callback: Callable):
        super().__init__()
        self.callback = callback

    @pyqtSlot()
    def run(self):
        try:
            self.succeeded.emit(self.callback(self.progress.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            self.finished.emit()
