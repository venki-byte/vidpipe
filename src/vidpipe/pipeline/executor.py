"""Runs a source and a list of stages, sequentially or overlapped.

Sequential mode
---------------
One thread. Each item is pushed through every stage before the next item is
read from the source (depth-first), so at most one item is in flight per stage
and the per-stage times add up to the wall-clock time. This is the mode for
variants A to D and the mode in which stage timings are easiest to trust.

Overlapped mode (``vidpipe.pipeline.overlap``): a thread per stage and a bounded
queue between stages. Both modes share the ``Stage`` interface and produce a ``RunStats``.

Ownership: the executor owns an item only while carrying it from one stage to
the next. Items returned by the last stage are released by the executor.

Timing: the executor asks a ``StageClock`` to time every ``process`` and
``flush`` call. The clock decides how to make GPU work measurable (see
``vidpipe.obs.timers``).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from vidpipe.pipeline.pool import BufferPool
from vidpipe.pipeline.queue import QueueStats
from vidpipe.pipeline.stage import Item, Source, Stage, StageContext, TraceSink

log = logging.getLogger(__name__)


class StageClock(Protocol):
    """Times one stage call. ``stop`` returns elapsed seconds for that call."""

    def start(self, stage_name: str, uses_gpu: bool) -> None:
        """Mark the start of a stage call."""

    def stop(self, stage_name: str, uses_gpu: bool) -> float:
        """Mark the end of a stage call and return its duration in seconds."""


class WallClock:
    """A ``StageClock`` that reads ``time.perf_counter`` and never touches the GPU.

    Correct for CPU stages. For GPU stages it measures only the time to *submit*
    work unless the stage itself synchronises; use ``vidpipe.obs.timers.SyncClock``
    for GPU pipelines.
    """

    def __init__(self) -> None:
        self._t0 = 0.0

    def start(self, stage_name: str, uses_gpu: bool) -> None:
        self._t0 = time.perf_counter()

    def stop(self, stage_name: str, uses_gpu: bool) -> float:
        return time.perf_counter() - self._t0


@dataclass
class RunStats:
    """What one pipeline run measured.

    ``stage_s`` is total seconds per stage name; ``group_s`` the same, summed
    per results-schema group. ``completions`` holds ``(frame_index,
    perf_counter)`` for every item the last stage emitted, in emission order.
    ``group_cumulative[k]`` is a copy of ``group_s`` taken when completion ``k`` was
    recorded; in sequential mode every stage has already logged its time for that item,
    so differences between two snapshots give stage time for exactly the items in
    between (used to exclude warm-up frames and the encoder's end-of-stream flush).
    """

    frames_out: int = 0
    wall_s: float = 0.0
    stage_s: dict[str, float] = field(default_factory=dict)
    stage_calls: dict[str, int] = field(default_factory=dict)
    group_s: dict[str, float] = field(default_factory=dict)
    completions: list[tuple[int, float]] = field(default_factory=list)
    started_at: float = 0.0
    cancelled: bool = False
    mode: str = "sequential"
    queue_wait_s: float = 0.0
    queue_stats: dict[str, QueueStats] = field(default_factory=dict)
    group_cumulative: list[dict[str, float]] = field(default_factory=list)

    def add(self, name: str, group: str, seconds: float) -> None:
        """Accumulate ``seconds`` against a stage and its group."""
        self.stage_s[name] = self.stage_s.get(name, 0.0) + seconds
        self.stage_calls[name] = self.stage_calls.get(name, 0) + 1
        self.group_s[group] = self.group_s.get(group, 0.0) + seconds


class PipelineError(RuntimeError):
    """A stage failed. The original exception is chained as ``__cause__``."""

    def __init__(self, stage_name: str, phase: str, item_index: int | None) -> None:
        where = f" on item {item_index}" if item_index is not None else ""
        super().__init__(
            f"stage '{stage_name}' failed during {phase}{where}. The original error is the "
            "cause of this exception (see the traceback above it)."
        )
        self.stage_name = stage_name
        self.phase = phase
        self.item_index = item_index


OnOutput = Callable[[Item], None]


class Executor:
    """Runs ``source -> stages[0] -> ... -> stages[-1]``.

    Inputs: a ``Source``, an ordered list of ``Stage`` objects (the last one is
    the sink), an optional ``StageClock`` and an optional cancel ``Event``.
    Output: ``RunStats``. On error every stage that was set up is torn down and
    ``PipelineError`` is raised from the original exception.
    """

    def __init__(
        self,
        source: Source,
        stages: Sequence[Stage],
        *,
        clock: StageClock | None = None,
        cancel: threading.Event | None = None,
        on_output: OnOutput | None = None,
        tracer: TraceSink | None = None,
        queue_depth: int = 2,
        pools: Sequence[BufferPool[Any]] = (),
    ) -> None:
        if not stages:
            raise ValueError("a pipeline needs at least one stage after the source.")
        names = [source.name, *(s.name for s in stages)]
        if len(set(names)) != len(names):
            raise ValueError(f"stage names must be unique within a pipeline, got {names}.")
        self.source = source
        self.stages = list(stages)
        self.clock: StageClock = clock if clock is not None else WallClock()
        self.cancel = cancel if cancel is not None else threading.Event()
        self.on_output = on_output
        self.tracer = tracer
        self.queue_depth = queue_depth
        self.pools = list(pools)

    def run(self, mode: str = "sequential") -> RunStats:
        """Run in ``"sequential"`` or ``"overlapped"`` mode."""
        if mode == "sequential":
            return self.run_sequential()
        if mode == "overlapped":
            return self.run_overlapped()
        raise ValueError(f"unknown execution mode {mode!r}. Use 'sequential' or 'overlapped'.")

    def run_overlapped(self) -> RunStats:
        """Run with a thread per stage. See ``vidpipe.pipeline.overlap``."""
        from vidpipe.pipeline.overlap import run_overlapped

        return run_overlapped(self)

    # -- sequential ---------------------------------------------------------

    def run_sequential(self) -> RunStats:
        """Run the pipeline on the calling thread. See the module docstring."""
        stats = RunStats(mode="sequential")
        ctx = StageContext(overlapped=False)
        ready: list[Source | Stage] = []
        failure: BaseException | None = None
        stats.started_at = time.perf_counter()
        try:
            parts: list[Source | Stage] = [self.source, *self.stages]
            for part in parts:
                self._setup(part, ctx)
                ready.append(part)
            for item in self._timed_source(stats):
                self._push(0, item, stats)
                if self.cancel.is_set():
                    stats.cancelled = True
                    log.warning("cancelled after item %d; flushing to a valid file", item.index)
                    break
            for i, stage in enumerate(self.stages):
                for out in self._timed(stage, "flush", None, stats, stage.flush):
                    self._push(i + 1, out, stats)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            stats.wall_s = time.perf_counter() - stats.started_at
            self._teardown(ready, failure)
        return stats

    def _timed_source(self, stats: RunStats) -> Iterator[Item]:
        src = self.source
        iterator = iter(src.items())
        while True:
            self.clock.start(src.name, False)
            try:
                item = next(iterator)
            except StopIteration:
                stats.add(src.name, src.group, self.clock.stop(src.name, False))
                return
            except Exception as exc:
                raise PipelineError(src.name, "items", None) from exc
            stats.add(src.name, src.group, self.clock.stop(src.name, False))
            yield item

    def _timed(
        self,
        stage: Stage,
        phase: str,
        item: Item | None,
        stats: RunStats,
        call: Callable[[], object],
    ) -> list[Item]:
        index = item.index if item is not None else None
        t_start = time.perf_counter()
        self.clock.start(stage.name, stage.uses_gpu)
        try:
            outs: list[Item] = list(call())  # type: ignore[call-overload]
        except Exception as exc:
            raise PipelineError(stage.name, phase, index) from exc
        seconds = self.clock.stop(stage.name, stage.uses_gpu)
        stats.add(stage.name, stage.group, seconds)
        if self.tracer is not None:
            self.tracer.complete(phase, stage.group, t_start, seconds, stage.name, {"index": index})
        return outs

    def _push(self, i: int, item: Item, stats: RunStats) -> None:
        if i == len(self.stages):
            stats.frames_out += 1
            stats.completions.append((item.index, time.perf_counter()))
            stats.group_cumulative.append(dict(stats.group_s))
            try:
                if self.on_output is not None:
                    self.on_output(item)
            finally:
                item.release()
            return
        stage = self.stages[i]
        outs = self._timed(stage, "process", item, stats, lambda: stage.process(item))
        release_consumed(item, outs)
        for out in outs:
            self._push(i + 1, out, stats)

    @staticmethod
    def _setup(part: Source | Stage, ctx: StageContext) -> None:
        try:
            part.setup(ctx)
        except Exception as exc:
            raise PipelineError(part.name, "setup", None) from exc

    @staticmethod
    def _guard(name: str, phase: str, index: int | None, call: Callable[[], object]) -> object:
        try:
            return call()
        except Exception as exc:
            raise PipelineError(name, phase, index) from exc

    @staticmethod
    def _teardown(parts: Sequence[Source | Stage], failure: BaseException | None) -> None:
        """Tear down in reverse order. A teardown error never hides the original one."""
        first: Exception | None = None
        for part in reversed(parts):
            try:
                part.teardown()
            except Exception as exc:
                log.exception("teardown of stage '%s' failed", part.name)
                first = first or PipelineError(part.name, "teardown", None)
                first.__cause__ = first.__cause__ or exc
        if first is not None and failure is None:
            raise first


def release_consumed(item: Item, outs: Sequence[Item]) -> None:
    """Release ``item``'s pool buffer after its stage returned, unless an output reuses it.

    The executor, not the stage, releases consumed inputs: in overlapped mode this
    happens after the stage's CUDA stream was synchronised, so the producer cannot
    overwrite a buffer the consumer's queued GPU work still reads.
    """
    if item.lease is not None and not any(o.lease is item.lease for o in outs):
        item.release()
