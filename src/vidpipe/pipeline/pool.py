"""A fixed-size pool of reusable buffers with wait-time metrics.

Allocating a GPU buffer per frame is slow and, on a 4 GB card, risky: the
allocator's cache grows with the number of live buffers, and a pipeline whose
producer is faster than its consumer would allocate without bound. A pool makes
the number of buffers a design-time constant:

* all buffers are created up front, so peak memory is known before the first
  frame and an out-of-memory error happens at start-up, not ten minutes in;
* ``acquire`` blocks when every buffer is in use, which is a second, independent
  form of back-pressure next to the bounded queues;
* the time spent blocked in ``acquire`` is recorded. A pool that is too small
  shows up as wait time in the results, not as a mystery slowdown.

Sizing rule (ADR 0004): a pool feeding the hand-off from producer P to consumer
C needs ``1 (being written by P) + queue depth between P and C + frames C holds
at once`` buffers. One fewer and the pipeline still works but P stalls; this is
measured in the Phase 6 pool-size experiment.

Ownership: a buffer is owned by the pool while free and by exactly one
``PoolLease`` holder while leased. ``PoolLease.release`` returns it; releasing
twice is a no-op. The pool never copies or clears buffer contents: a freshly
acquired buffer holds stale data and the producer must overwrite all of it.

Thread safety: ``acquire`` and ``release`` may be called from any threads.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


class PoolAborted(Exception):
    """The pool was aborted while a caller waited for a buffer."""


class PoolExhausted(TimeoutError):
    """No buffer became free within the timeout."""


@dataclass
class PoolStats:
    """Counters of one pool. Waits are seconds spent blocked in ``acquire``."""

    acquires: int = 0
    waits: int = 0
    wait_s: float = 0.0
    max_wait_s: float = 0.0
    max_in_use: int = 0


class PoolLease(Generic[T]):
    """One leased buffer. ``buffer`` is valid until ``release`` is called."""

    __slots__ = ("_pool", "_released", "buffer")

    def __init__(self, pool: BufferPool[T], buffer: T) -> None:
        self._pool = pool
        self.buffer = buffer
        self._released = False

    def release(self) -> None:
        """Return the buffer to the pool. Idempotent and thread-safe."""
        self._pool._give_back(self)

    def __enter__(self) -> T:
        return self.buffer

    def __exit__(self, *exc: object) -> None:
        self.release()


class BufferPool(Generic[T]):
    """``size`` buffers made by ``factory``, leased one at a time.

    Inputs: ``factory`` is called ``size`` times in the constructor, on the
    constructing thread; ``name`` appears in errors and metrics.
    """

    def __init__(self, factory: Callable[[], T], size: int, name: str = "pool") -> None:
        if size < 1:
            raise ValueError(f"pool '{name}' needs size >= 1, got {size}.")
        self.name = name
        self.size = size
        self.stats = PoolStats()
        self._free: list[T] = [factory() for _ in range(size)]
        self._cond = threading.Condition()
        self._aborted = False

    @property
    def in_use(self) -> int:
        """Number of buffers currently leased."""
        with self._cond:
            return self.size - len(self._free)

    @property
    def free(self) -> int:
        """Number of buffers currently available."""
        with self._cond:
            return len(self._free)

    def acquire(self, timeout: float | None = None) -> PoolLease[T]:
        """Lease a buffer, blocking until one is free.

        Raises ``PoolAborted`` if the pool is aborted and ``PoolExhausted`` after
        ``timeout`` seconds (which, for a correctly sized pool, means a consumer
        leaked or stalled).
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            start = time.perf_counter()
            waited = False
            while True:
                if self._aborted:
                    raise PoolAborted(self.name)
                if self._free:
                    break
                waited = True
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise PoolExhausted(
                        f"pool '{self.name}': all {self.size} buffers stayed in use for "
                        f"{timeout} s. A stage is holding a buffer without releasing it, or "
                        "the pool is smaller than the number of frames in flight."
                    )
                self._cond.wait(remaining)
            if waited:
                elapsed = time.perf_counter() - start
                self.stats.waits += 1
                self.stats.wait_s += elapsed
                self.stats.max_wait_s = max(self.stats.max_wait_s, elapsed)
            buffer = self._free.pop()
            self.stats.acquires += 1
            self.stats.max_in_use = max(self.stats.max_in_use, self.size - len(self._free))
            return PoolLease(self, buffer)

    def _give_back(self, lease: PoolLease[T]) -> None:
        with self._cond:
            if lease._released:
                return
            lease._released = True
            self._free.append(lease.buffer)
            self._cond.notify()

    def abort(self) -> None:
        """Wake every blocked ``acquire`` with ``PoolAborted``. Idempotent."""
        with self._cond:
            self._aborted = True
            self._cond.notify_all()
