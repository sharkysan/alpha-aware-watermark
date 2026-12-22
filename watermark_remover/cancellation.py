from __future__ import annotations

import threading


class PipelineCancelled(RuntimeError):
    """Raised at the next safe point after a run was asked to stop."""

    def __init__(self) -> None:
        super().__init__("Processing was stopped.")


class CancelToken:
    """Thread-safe stop signal shared between a caller and a running pipeline."""

    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise PipelineCancelled
