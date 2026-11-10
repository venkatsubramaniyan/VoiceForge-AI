import asyncio
import logging
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass


logger = logging.getLogger(__name__)


@dataclass
class _ActiveResponse:
    task: asyncio.Task[None]
    loop: asyncio.AbstractEventLoop
    cancellation_requested: bool = False


class StreamingInterruptionHandle:
    """Caller-owned, thread-safe interruption of the currently tracked response."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: _ActiveResponse | None = None

    def interrupt(self) -> bool:
        """Schedule cancellation, without waiting; return whether newly requested."""
        with self._lock:
            return self._request_cancel(self._active)

    @contextmanager
    def track(
        self, task: asyncio.Task[None]
    ) -> Generator[None, None, None]:
        """Track an owned response task on its loop; supersede the previous one."""
        response = _ActiveResponse(task, asyncio.get_running_loop())
        if task.get_loop() is not response.loop:
            raise ValueError("Response task must belong to the current event loop")
        with self._lock:
            self._request_cancel(self._active)
            self._active = response
        try:
            yield
        finally:
            with self._lock:
                if self._active is response:
                    self._active = None

    @staticmethod
    def _cancel_on_loop(response: _ActiveResponse) -> None:
        if not response.task.done():
            response.task.cancel()

    def _request_cancel(self, response: _ActiveResponse | None) -> bool:
        if response is None or response.cancellation_requested:
            return False
        try:
            response.loop.call_soon_threadsafe(self._cancel_on_loop, response)
        except RuntimeError:
            logger.exception("Could not schedule streaming response interruption")
            return False
        response.cancellation_requested = True
        return True
