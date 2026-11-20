"""Overlapped execution: one thread per stage, bounded queues between them.

Topology: ``source -> q0 -> stage0 -> q1 -> stage1 -> ... -> stage(n-1)`` where the
last stage is the sink (its outputs are counted, passed to ``on_output`` and
released). Each stage's ``setup``/``process``/``flush``/``teardown`` run on its own
thread, so thread-affine resources (CUDA streams, codec sessions) are safe.

Back-pressure: ``BoundedQueue.put`` blocks when full, so a slow stage stalls the
ones before it and memory stays bounded.

CUDA streams: a stage with ``uses_gpu`` gets its own ``torch.cuda.Stream`` (created
lazily, only if CUDA exists) and runs ``process`` inside ``torch.cuda.stream``.
Hand-off rule (``_handoff``): before an item goes to the next stage, the producing
stage synchronises its own stream. Then the consumer, on a different stream, can
read the data safely. The input item's pool lease is released only after that
synchronise (see ``release_consumed``). This is the simplest correct rule; the
cheaper alternative is a ``torch.cuda.Event`` recorded by the producer and waited
on by the consumer's stream (``stream.wait_event``), left for the Phase 6 study.

Errors: the first exception in any thread aborts every queue and pool (waking all
blocked threads), leftover items are released, all threads join, each set-up stage
is torn down on its own thread, and ``PipelineError`` is raised on the caller's
thread chained to the original exception.

Timing: stage time is wall time of ``process``/``flush`` including the stream
synchronise. ``queue_wait`` is time blocked in queue get/put (it includes
legitimate idle time such as waiting for the first frame).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
import time
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from vidpipe.pipeline.pool import PoolAborted
from vidpipe.pipeline.queue import BoundedQueue, QueueAborted, QueueClosed
from vidpipe.pipeline.stage import Item, Source, Stage, StageContext

if TYPE_CHECKING:
    from vidpipe.pipeline.executor import Executor, RunStats

log = logging.getLogger(__name__)

WATCHDOG_INTERVAL_S = 30.0
_QUIET = (QueueAborted, PoolAborted)


def _make_stream(stage: Stage) -> Any:
    """A CUDA stream for a GPU stage, or None (CPU stage / no CUDA)."""
    if not stage.uses_gpu:
        return None
    import torch

    return torch.cuda.Stream() if torch.cuda.is_available() else None


def _handoff(stream: Any) -> None:
    """Make the stage's queued GPU work complete before the item is passed on."""
    if stream is not None:
        stream.synchronize()


def run_overlapped(ex: Executor) -> RunStats:
    """Run ``ex`` with a thread per stage. See the module docstring."""
    from vidpipe.pipeline.executor import PipelineError, RunStats, release_consumed

    stats = RunStats(mode="overlapped")
    stages = ex.stages
    n = len(stages)
    names = [ex.source.name, *(s.name for s in stages)]
    queues = [BoundedQueue[Item](ex.queue_depth, f"{names[i]}->{names[i + 1]}") for i in range(n)]
    lock = threading.Lock()
    state: dict[str, Any] = {"error": None, "info": None}
    setup_done: list[Source | Stage] = []

    def timed_add(name: str, group: str, seconds: float) -> None:
        with lock:
            stats.add(name, group, seconds)

    def fail(exc: BaseException, name: str, phase: str, index: int | None) -> None:
        with lock:
            first = state["error"] is None
            if first:
                state["error"], state["info"] = exc, (name, phase, index)
        if first:
            log.error("stage '%s' failed during %s: %s", name, phase, exc)
            for q in queues:
                for leftover in q.abort():
                    leftover.release()
            for pool in ex.pools:
                pool.abort()

    def trace_depth(q: BoundedQueue[Item]) -> None:
        if ex.tracer is not None:
            ex.tracer.counter(f"queue:{q.name}", time.perf_counter(), {"depth": float(len(q))})

    def send(q: BoundedQueue[Item], items: Iterable[Item], stream: Any) -> None:
        pending = list(items)
        try:
            while pending:
                _handoff(stream)
                q.put(pending[0])
                pending.pop(0)
                trace_depth(q)
        finally:
            for leftover in pending:
                leftover.release()

    def source_thread() -> None:
        src, q = ex.source, queues[0]
        try:
            try:
                src.setup(StageContext(overlapped=True))
            except Exception as exc:
                fail(exc, src.name, "setup", None)
                return
            with lock:
                setup_done.append(src)
            iterator = iter(src.items())
            while True:
                t0 = time.perf_counter()
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                timed_add(src.name, src.group, time.perf_counter() - t0)
                try:
                    q.put(item)
                except BaseException:
                    item.release()
                    raise
                trace_depth(q)
                if ex.cancel.is_set():
                    stats.cancelled = True
                    log.warning("cancelled after item %d; flushing to a valid file", item.index)
                    break
            q.close()
        except _QUIET:
            pass
        except Exception as exc:
            fail(exc, src.name, "items", None)
        finally:
            _teardown(src)

    def run_stage(
        i: int, stage: Stage, stream: Any, call: Callable[[], Iterable[Item]]
    ) -> list[Item]:
        t0 = time.perf_counter()
        if stream is not None:
            import torch

            with torch.cuda.stream(stream):
                outs = list(call())
        else:
            outs = list(call())
        _handoff(stream)
        dt = time.perf_counter() - t0
        timed_add(stage.name, stage.group, dt)
        if ex.tracer is not None:
            ex.tracer.complete("run", stage.group, t0, dt, stage.name)
        return outs

    def stage_thread(i: int) -> None:
        stage, q_in = stages[i], queues[i]
        q_out = queues[i + 1] if i < n - 1 else None
        stream = _make_stream(stage)
        phase, index = "setup", None
        try:
            stage.setup(StageContext(overlapped=True, stream=stream))
            with lock:
                setup_done.append(stage)

            def emit(outs: list[Item]) -> None:
                if q_out is not None:
                    send(q_out, outs, stream)
                    return
                for o in outs:
                    stats_lock_record(o)

            def stats_lock_record(o: Item) -> None:
                with lock:
                    stats.frames_out += 1
                    stats.completions.append((o.index, time.perf_counter()))
                    stats.group_cumulative.append(dict(stats.group_s))
                try:
                    if ex.on_output is not None:
                        ex.on_output(o)
                finally:
                    o.release()

            while True:
                try:
                    item = q_in.get()
                except QueueClosed:
                    break
                phase, index = "process", item.index
                try:
                    outs = run_stage(i, stage, stream, functools.partial(stage.process, item))
                except BaseException:
                    item.release()
                    raise
                release_consumed(item, outs)
                emit(outs)
            phase, index = "flush", None
            emit(run_stage(i, stage, stream, stage.flush))
            if q_out is not None:
                q_out.close()
        except _QUIET:
            pass
        except Exception as exc:
            fail(exc, stage.name, phase, index)
        finally:
            _teardown(stage)

    def _teardown(part: Source | Stage) -> None:
        with lock:
            if part not in setup_done:
                return
        try:
            part.teardown()
        except Exception as exc:
            log.exception("teardown of '%s' failed", part.name)
            with lock:
                state.setdefault("teardown", (part.name, exc))

    stats.started_at = time.perf_counter()
    threads = [threading.Thread(target=source_thread, name=ex.source.name, daemon=True)]
    threads += [
        threading.Thread(target=stage_thread, args=(i,), name=stages[i].name, daemon=True)
        for i in range(n)
    ]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(WATCHDOG_INTERVAL_S)
                if t.is_alive():
                    log.warning(
                        "still waiting; alive threads: %s",
                        [x.name for x in threads if x.is_alive()],
                    )
    except KeyboardInterrupt:
        ex.cancel.set()
        fail(KeyboardInterrupt(), "executor", "interrupt", None)
        for t in threads:
            t.join()
        raise
    finally:
        stats.wall_s = time.perf_counter() - stats.started_at

    for q in queues:
        stats.queue_stats[q.name] = q.stats
        stats.queue_wait_s += q.stats.put_wait_s + q.stats.get_wait_s
    stats.group_s["queue_wait"] = stats.queue_wait_s
    if state["error"] is not None:
        name, phase, index = state["info"]
        raise PipelineError(name, phase, index) from state["error"]
    if "teardown" in state:
        name, exc = state["teardown"]
        raise PipelineError(name, "teardown", None) from exc
    return stats


@contextlib.contextmanager
def install_sigint_handler(cancel: threading.Event) -> Any:
    """First Ctrl-C sets ``cancel`` (graceful, valid partial file); the second raises."""
    import signal

    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGINT)

    def handler(signum: int, frame: Any) -> None:
        if cancel.is_set():
            signal.signal(signal.SIGINT, previous)
            raise KeyboardInterrupt
        log.warning("Ctrl-C: finishing in-flight frames and closing the output (again to abort)")
        cancel.set()

    signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
