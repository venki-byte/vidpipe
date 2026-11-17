"""A bounded FIFO queue with back-pressure, close and abort.

Why not ``queue.Queue``: a pipeline needs two different ways for a queue to end.

* ``close()`` is the normal end of stream. The producer says "no more items";
  consumers drain what is left and then get ``QueueClosed``.
* ``abort()`` is the emergency stop used on error or cancellation. Every
  blocked producer and consumer wakes immediately with ``QueueAborted``, and the
  items still inside are handed back so their buffers can be released.

``queue.Queue`` has neither (``shutdown`` arrived only in Python 3.13), and
emulating them with sentinel objects breaks as soon as a producer is blocked on
a full queue while the consumer has died: nobody is left to read the sentinel.

Back-pressure: ``put`` blocks while the queue is full. That is the whole flow
control mechanism of the pipeline. A slow encoder fills its input queue, which
blocks the stage before it, and so on back to the decoder; memory use is
bounded by the queue sizes instead of growing with the length of the video.

Ownership: an item belongs to the queue between ``put`` returning and ``get``
returning. The queue never touches the item itself.

Thread safety: all methods may be called from any thread.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


class QueueClosed(Exception):
    """The queue was closed: ``get`` found it empty, or ``put`` was called after close."""


class QueueAborted(Exception):
    """The queue was aborted; the pipeline is shutting down."""


@dataclass
class QueueStats:
    """Counters of one queue. Waits are total seconds spent blocked."""

    puts: int = 0
    gets: int = 0
    put_wait_s: float = 0.0
    get_wait_s: float = 0.0
    max_depth: int = 0


class BoundedQueue(Generic[T]):
    """FIFO queue holding at most ``maxsize`` items.

    Inputs: ``maxsize`` >= 1 and an optional ``name`` used in error messages.
    """

    def __init__(self, maxsize: int, name: str = "queue") -> None:
        if maxsize < 1:
            raise ValueError(f"queue '{name}' needs maxsize >= 1, got {maxsize}.")
        self.maxsize = maxsize
        self.name = name
        self.stats = QueueStats()
        self._items: deque[T] = deque()
        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)
        self._closed = False
        self._aborted = False

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    @property
    def closed(self) -> bool:
        """True once ``close`` or ``abort`` has been called."""
        with self._lock:
            return self._closed or self._aborted

    def put(self, item: T, timeout: float | None = None) -> None:
        """Append ``item``, blocking while the queue is full.

        Raises ``QueueAborted`` if the queue is or becomes aborted, ``QueueClosed``
        if it was closed (a producer bug), and ``TimeoutError`` after ``timeout``
        seconds. On any exception the caller still owns ``item``.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._not_full:
            start = time.perf_counter()
            try:
                while True:
                    if self._aborted:
                        raise QueueAborted(self.name)
                    if self._closed:
                        raise QueueClosed(f"put on closed queue '{self.name}'")
                    if len(self._items) < self.maxsize:
                        break
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(
                            f"queue '{self.name}' stayed full for {timeout} s; the consumer "
                            "has stalled."
                        )
                    self._not_full.wait(remaining)
            finally:
                self.stats.put_wait_s += time.perf_counter() - start
            self._items.append(item)
            self.stats.puts += 1
            self.stats.max_depth = max(self.stats.max_depth, len(self._items))
            self._not_empty.notify()

    def get(self, timeout: float | None = None) -> T:
        """Remove and return the oldest item, blocking while the queue is empty.

        Raises ``QueueClosed`` when the queue is closed and drained,
        ``QueueAborted`` if it is or becomes aborted, and ``TimeoutError`` after
        ``timeout`` seconds.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._not_empty:
            start = time.perf_counter()
            try:
                while True:
                    if self._aborted:
                        raise QueueAborted(self.name)
                    if self._items:
                        break
                    if self._closed:
                        raise QueueClosed(self.name)
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(
                            f"queue '{self.name}' stayed empty for {timeout} s; the producer "
                            "has stalled."
                        )
                    self._not_empty.wait(remaining)
            finally:
                self.stats.get_wait_s += time.perf_counter() - start
            item = self._items.popleft()
            self.stats.gets += 1
            self._not_full.notify()
            return item

    def close(self) -> None:
        """Signal end of stream. Items already queued can still be read. Idempotent."""
        with self._lock:
            self._closed = True
            self._not_empty.notify_all()
            self._not_full.notify_all()

    def abort(self) -> list[T]:
        """Stop the queue now and return the items it still held.

        Every blocked ``put`` and ``get`` raises ``QueueAborted``. The caller
        becomes the owner of the returned items and must release their buffers.
        Idempotent: a second call returns an empty list.
        """
        with self._lock:
            self._aborted = True
            leftover = list(self._items)
            self._items.clear()
            self._not_empty.notify_all()
            self._not_full.notify_all()
            return leftover
