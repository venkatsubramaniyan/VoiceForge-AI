import asyncio
import threading
from collections import deque
from typing import Generic, TypeVar


T = TypeVar("T")


class CallbackBuffer(Generic[T]):
    """Bounded push bridge; overflow is a terminal error, never silent audio loss."""

    def __init__(self, capacity: int, overflow: T) -> None:
        self._loop = asyncio.get_running_loop()
        self._capacity = capacity
        self._overflow = overflow
        self._items: deque[T] = deque()
        self._lock = threading.Lock()
        self._wake = asyncio.Event()
        self._notified = False
        self._failed = False

    def publish(self, item: T) -> None:
        with self._lock:
            if self._failed:
                return
            if len(self._items) >= self._capacity:
                self._items.clear()
                self._items.append(self._overflow)
                self._failed = True
            else:
                self._items.append(item)
            if not self._notified:
                self._notified = True
                self._loop.call_soon_threadsafe(self._wake.set)

    async def get(self) -> T:
        while True:
            with self._lock:
                if self._items:
                    return self._items.popleft()
                self._wake.clear()
                self._notified = False
            await self._wake.wait()
