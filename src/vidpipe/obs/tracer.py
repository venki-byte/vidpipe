"""Chrome trace-event recorder (opens in Perfetto: https://ui.perfetto.dev).

Records spans ("X" complete events) and counters ("C" events) from any thread
and writes them as JSON. Times arrive as ``time.perf_counter()`` seconds and are
stored in microseconds relative to the tracer's creation. Each ``tid`` string
(a stage name) gets a stable small integer thread id plus a ``thread_name``
metadata event so Perfetto labels the rows.

Memory is bounded: after ``max_events`` events further ones are counted in
``dropped`` (written as metadata) instead of stored. Thread-safe.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_MAX_EVENTS = 500_000
PID = 1


class Tracer:
    """Implements ``vidpipe.pipeline.stage.TraceSink``."""

    def __init__(self, max_events: int = DEFAULT_MAX_EVENTS) -> None:
        self._t0 = time.perf_counter()
        self._max = max_events
        self._events: list[dict[str, Any]] = []
        self._tids: dict[str, int] = {}
        self._lock = threading.Lock()
        self.dropped = 0

    def _us(self, t_s: float) -> float:
        return (t_s - self._t0) * 1e6

    def _tid(self, name: str) -> int:
        return self._tids.setdefault(name, len(self._tids) + 1)

    def _add(self, event: dict[str, Any]) -> None:
        if len(self._events) >= self._max:
            self.dropped += 1
        else:
            self._events.append(event)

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
        with self._lock:
            self._add(
                {
                    "name": name,
                    "cat": cat,
                    "ph": "X",
                    "ts": self._us(start_s),
                    "dur": dur_s * 1e6,
                    "pid": PID,
                    "tid": self._tid(tid),
                    "args": args or {},
                }
            )

    def counter(self, name: str, ts_s: float, values: dict[str, float]) -> None:
        """Record counter series values at a time."""
        with self._lock:
            self._add(
                {"name": name, "ph": "C", "ts": self._us(ts_s), "pid": PID, "args": dict(values)}
            )

    @contextmanager
    def span(self, name: str, cat: str, tid: str, **args: Any) -> Iterator[None]:
        """Time a ``with`` block as one span."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.complete(name, cat, start, time.perf_counter() - start, tid, args)

    @property
    def events(self) -> list[dict[str, Any]]:
        """Snapshot of the recorded events (without metadata)."""
        with self._lock:
            return list(self._events)

    def save(self, path: Path) -> Path:
        """Write the trace JSON and return the path."""
        with self._lock:
            meta: list[dict[str, Any]] = [
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": PID,
                    "tid": tid,
                    "args": {"name": name},
                }
                for name, tid in self._tids.items()
            ]
            payload = {
                "traceEvents": meta + self._events,
                "displayTimeUnit": "ms",
                "metadata": {"dropped_events": self.dropped},
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path
