"""Timing asynchronous GPU work correctly.

CUDA calls return as soon as the work is *queued*. A ``perf_counter`` pair around
a GPU stage therefore measures only submission time, and the real cost lands in
whichever later call happens to block. Two correct tools live here:

``SyncClock`` (a ``StageClock``): for GPU stages it calls ``torch.cuda.synchronize``
before starting and before stopping the timer. The interval then covers the
stage's CPU work *and* all GPU work it queued. It includes the cost of the
synchronise itself (idle GPU: microseconds) and it serialises the pipeline, so
it is only for sequential runs, where stage times should add up to wall time.
CPU stages are timed with plain ``perf_counter``. State is per thread.

``CudaEventTimer``: records CUDA events on a stream and reads the elapsed GPU
time later. It measures GPU execution between the two events only (not CPU
submission, not waiting), does not stall the pipeline while recording, and is
the tool for overlapped runs and kernel-level experiments.
"""

from __future__ import annotations

import threading
import time


class SyncClock:
    """``StageClock`` that synchronises the GPU around GPU stages."""

    def __init__(self) -> None:
        self._local = threading.local()

    @staticmethod
    def _sync() -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def start(self, stage_name: str, uses_gpu: bool) -> None:
        """Begin timing a stage call (drains earlier GPU work first for GPU stages)."""
        if uses_gpu:
            self._sync()
        self._local.t0 = time.perf_counter()

    def stop(self, stage_name: str, uses_gpu: bool) -> float:
        """End timing; returns seconds including queued GPU work for GPU stages."""
        if uses_gpu:
            self._sync()
        return time.perf_counter() - float(self._local.t0)


class CudaEventTimer:
    """Measure GPU time between two points on a stream with CUDA events."""

    def __init__(self, stream: object | None = None) -> None:
        import torch

        self._stream = stream
        self._start = torch.cuda.Event(enable_timing=True)
        self._end = torch.cuda.Event(enable_timing=True)

    def begin(self) -> None:
        """Record the start event on the stream (asynchronous)."""
        self._start.record(self._stream)

    def finish(self) -> None:
        """Record the end event on the stream (asynchronous)."""
        self._end.record(self._stream)

    def elapsed_ms(self) -> float:
        """Wait for the end event and return the GPU milliseconds between the events."""
        self._end.synchronize()
        return float(self._start.elapsed_time(self._end))
