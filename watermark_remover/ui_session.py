"""Background runs, live progress and the stop signal for each browser session."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime

from .cancellation import CancelToken, PipelineCancelled
from .progress import PipelineProgress, ProgressReporter
from .ui_render import LogEntry

MAX_LOG_ENTRIES = 500
REFRESH_SECONDS = 0.5

RunJob = Callable[[ProgressReporter, CancelToken], tuple[str, str, str]]


@dataclass
class RunSnapshot:
    """What the UI shows at one moment of a run."""

    state: str
    fraction: float
    message: str
    elapsed: float
    video: str | None = None
    report: str | None = None


@dataclass
class UiSession:
    """Log and stop control of one browser tab."""

    log: list[LogEntry] = field(default_factory=list)
    cancel: CancelToken | None = None

    def add_log(self, message: str, level: str = "info") -> None:
        self.log.append(LogEntry(datetime.now().strftime("%H:%M:%S"), message, level))
        del self.log[:-MAX_LOG_ENTRIES]

    def stop(self) -> bool:
        """Ask the active run to stop; return False when nothing is running."""
        if self.cancel is None or self.cancel.cancelled:
            return False
        self.cancel.cancel()
        self.add_log("Stop requested…", "warn")
        return True

    def run(self, job: RunJob) -> Iterator[RunSnapshot]:
        """Run a job in a worker thread and yield snapshots until it ends."""
        if self.cancel is not None:
            raise RuntimeError("A run is already active in this browser tab.")
        token = self.cancel = CancelToken()
        updates: queue.Queue[PipelineProgress] = queue.Queue()
        outcome: list[tuple[str, str, str] | BaseException] = []

        def work() -> None:
            try:
                outcome.append(job(lambda update: updates.put(update), token))
            except BaseException as exc:  # noqa: BLE001 - reported to the user by _finish()
                outcome.append(exc)

        worker = threading.Thread(target=work, name="watermark-run", daemon=True)
        started = time.monotonic()
        snapshot = RunSnapshot("running", 0.0, "Starting…", 0.0)
        try:
            worker.start()
            while True:
                finished = not worker.is_alive()
                while not updates.empty():
                    update = updates.get_nowait()
                    if update.message != snapshot.message:
                        self.add_log(update.message)
                    snapshot.fraction, snapshot.message = update.fraction, update.message
                snapshot.elapsed = time.monotonic() - started
                if finished:
                    break
                yield snapshot
                worker.join(timeout=REFRESH_SECONDS)
            yield self._finish(snapshot, outcome[0])
        finally:
            # Also reached when the browser tab goes away: do not leave the GPU busy.
            token.cancel()
            worker.join(timeout=30)
            self.cancel = None

    def _finish(
        self,
        snapshot: RunSnapshot,
        outcome: tuple[str, str, str] | BaseException,
    ) -> RunSnapshot:
        if isinstance(outcome, PipelineCancelled):
            snapshot.state, snapshot.message = "stopped", "Processing was stopped."
            self.add_log(snapshot.message, "warn")
        elif isinstance(outcome, BaseException):
            snapshot.state = "failed"
            snapshot.message = str(outcome) or type(outcome).__name__
            self.add_log(snapshot.message, "error")
        else:
            video, report, message = outcome
            snapshot.state, snapshot.fraction, snapshot.message = "done", 1.0, message
            snapshot.video, snapshot.report = video, report
            self.add_log(f"Saved: {video}" if video else message, "ok")
        return snapshot


class SessionStore:
    """Look up UI sessions by Gradio's session hash."""

    def __init__(self) -> None:
        self._sessions: dict[str, UiSession] = {}
        self._lock = threading.Lock()

    def get(self, key: str | None) -> UiSession:
        with self._lock:
            return self._sessions.setdefault(key or "local", UiSession())

    def discard(self, key: str | None) -> None:
        with self._lock:
            session = self._sessions.pop(key or "local", None)
        if session is not None:
            session.stop()
