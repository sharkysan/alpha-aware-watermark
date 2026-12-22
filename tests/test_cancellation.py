import sys
import threading
import time

import pytest

from watermark_remover.cancellation import CancelToken, PipelineCancelled
from watermark_remover.infra import SubprocessCommandRunner


def test_token_raises_only_after_cancel() -> None:
    token = CancelToken()
    token.raise_if_cancelled()
    token.cancel()
    assert token.cancelled
    with pytest.raises(PipelineCancelled):
        token.raise_if_cancelled()


def test_runner_stops_a_running_command_quickly() -> None:
    token = CancelToken()
    threading.Timer(0.5, token.cancel).start()
    started = time.monotonic()
    with pytest.raises(PipelineCancelled):
        SubprocessCommandRunner(token).run([sys.executable, "-c", "import time; time.sleep(60)"])
    assert time.monotonic() - started < 15


def test_runner_does_not_start_after_cancel() -> None:
    token = CancelToken()
    token.cancel()
    with pytest.raises(PipelineCancelled):
        SubprocessCommandRunner(token).run(["this-command-does-not-exist"])
