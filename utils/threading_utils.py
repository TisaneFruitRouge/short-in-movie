"""Threading utilities for running the pipeline without blocking the GUI."""

import threading
import traceback
from typing import Any, Callable


class WorkerThread(threading.Thread):
    """Daemon thread that runs a callable and reports results back to the GUI."""

    def __init__(
        self,
        target: Callable,
        args: tuple = (),
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[Exception, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ):
        super().__init__(daemon=True)
        self._target_fn = target
        self._args = args
        self._on_success = on_success
        self._on_error = on_error
        self.cancel_event = cancel_event or threading.Event()

    def run(self) -> None:
        try:
            result = self._target_fn(*self._args)
            if self._on_success and not self.cancel_event.is_set():
                self._on_success(result)
        except Exception as e:
            if self._on_error and not self.cancel_event.is_set():
                tb = traceback.format_exc()
                self._on_error(e, tb)
