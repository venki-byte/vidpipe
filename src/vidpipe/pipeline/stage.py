"""The unit of work (``Item``) and the unit of processing (``Stage``).

Every pipeline variant, A to E, is a list of ``Stage`` objects run by one
``Executor``. A stage receives one item and returns zero or more items, because
video stages are not one-in-one-out: a decoder holds frames back to reorder
them, and an encoder emits packets late. ``flush`` drains whatever a stage is
still holding once its input has ended; forgetting it loses the tail of the
video, which the frame-count check exists to catch.

Ownership rule
--------------
An ``Item`` and the buffer in ``Item.data`` have exactly one owner at a time.
A stage owns an item from the moment ``process`` receives it. Returning an item
from ``process`` or ``flush`` hands ownership to the executor, which hands it to
the next stage. If the payload is backed by a pool buffer, ``Item.lease`` is
set. A stage does NOT release its input: after ``process`` returns (and, in
overlapped mode, after the stage's CUDA stream was synchronised) the executor
releases the input's lease unless an output item reuses that same lease. This
guarantees the producer never overwrites a buffer the consumer's queued GPU work
still reads. Releasing twice is a no-op.

Threading: in sequential mode all stages run on the caller's thread. In
overlapped mode each stage runs on its own thread and its ``setup``,
``process``, ``flush`` and ``teardown`` are all called on that thread, so a
stage may keep thread-affine resources (a CUDA stream, a codec session).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Protocol


class Lease(Protocol):
    """A borrowed pool buffer. ``release`` returns it to its pool; idempotent."""

    def release(self) -> None:
        """Return the buffer to its pool."""


@dataclass
class Item:
    """One unit flowing between stages: a packet, a frame, or a tensor.

    ``index`` is the presentation-order frame number (or packet number before
    decode). ``pts`` is the presentation timestamp in units of ``time_base``.
    ``data`` is the payload; its type, device, dtype and layout are defined by
    the stage that produced it (each stage documents what it emits).
    ``lease`` is the pool buffer backing ``data``, if any.
    """

    index: int
    pts: int
    time_base: Fraction
    data: Any
    lease: Lease | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def release(self) -> None:
        """Return the backing pool buffer, if there is one. Safe to call twice."""
        lease, self.lease = self.lease, None
        if lease is not None:
            lease.release()

    def derive(self, data: Any, lease: Lease | None = None) -> Item:
        """Return a new item with the same identity and timestamps but a new payload."""
        return Item(self.index, self.pts, self.time_base, data, lease, dict(self.meta))


@dataclass
class StageContext:
    """What the executor gives a stage at ``setup``.

    ``stream`` is the ``torch.cuda.Stream`` the stage must issue its GPU work on
    (None for CPU stages and in sequential mode, where the default stream is
    used). ``overlapped`` tells a stage whether other stages run concurrently.
    """

    overlapped: bool = False
    stream: Any = None
    extras: dict[str, Any] = field(default_factory=dict)


class Stage(ABC):
    """One step of a pipeline.

    Class attributes:
      ``name``    unique name inside a pipeline, used in traces and errors.
      ``group``   the results-schema bucket this stage's time is reported under
                  (``decode``, ``to_rgb``, ``infer``, ``to_nv12``, ``encode``).
      ``uses_gpu`` True if the stage issues asynchronous CUDA work, in which
                  case the executor synchronises before stopping its timer.
    """

    name: str = "stage"
    group: str = "decode"
    uses_gpu: bool = False

    def setup(self, ctx: StageContext) -> None:  # noqa: B027 - optional hook
        """Acquire resources. Called once, on the stage's own thread."""

    @abstractmethod
    def process(self, item: Item) -> Iterable[Item]:
        """Consume one item and return zero or more output items."""

    def flush(self) -> Iterable[Item]:
        """Return any items still held after the input ended. Called once."""
        return ()

    def teardown(self) -> None:  # noqa: B027 - optional hook
        """Release resources. Called once, even after an error, on the stage's thread."""


class Source(ABC):
    """Produces the first items of a pipeline (for example demuxed packets)."""

    name: str = "source"
    group: str = "decode"

    def setup(self, ctx: StageContext) -> None:  # noqa: B027 - optional hook
        """Acquire resources. Called once."""

    @abstractmethod
    def items(self) -> Iterable[Item]:
        """Yield items until the input is exhausted."""

    def teardown(self) -> None:  # noqa: B027 - optional hook
        """Release resources. Called once, even after an error."""


class TraceSink(Protocol):
    """Receives trace events. Times are ``time.perf_counter()`` seconds."""

    def complete(
        self,
        name: str,
        cat: str,
        start_s: float,
        dur_s: float,
        tid: str,
        args: dict[str, Any] | None = None,
    ) -> None:
        """Record a finished span."""

    def counter(self, name: str, ts_s: float, values: dict[str, float]) -> None:
        """Record counter values at a time."""
