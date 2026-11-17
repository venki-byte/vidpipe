"""Overlapped executor: equivalence with sequential, back-pressure, errors, cancel, leases."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Iterable
from fractions import Fraction

import pytest

from vidpipe.pipeline.executor import Executor, PipelineError
from vidpipe.pipeline.pool import BufferPool
from vidpipe.pipeline.stage import Item, Source, Stage, StageContext

TB = Fraction(1, 30)


class Src(Source):
    name = "source"

    def __init__(self, n: int, pool: BufferPool[list[int]] | None = None) -> None:
        self.n, self.pool = n, pool

    def items(self) -> Iterable[Item]:
        for i in range(self.n):
            lease = self.pool.acquire() if self.pool else None
            yield Item(i, i * 10, TB, i, lease)


class Add(Stage):
    group = "infer"

    def __init__(self, name: str, delay: float = 0.0, seed: int = 0) -> None:
        self.name, self.delay, self.rng = name, delay, random.Random(seed)
        self.log: list[str] = []

    def setup(self, ctx: StageContext) -> None:
        self.thread = threading.current_thread()

    def process(self, item: Item) -> Iterable[Item]:
        assert threading.current_thread() is self.thread  # all calls on the stage's own thread
        if self.delay:
            time.sleep(self.rng.random() * self.delay)
        return [item.derive(item.data + 1, item.lease)]

    def teardown(self) -> None:
        self.log.append("teardown")


class Hold(Stage):
    name = "hold"

    def __init__(self, depth: int) -> None:
        self.depth, self.held = depth, []  # type: ignore[var-annotated]

    def process(self, item: Item) -> Iterable[Item]:
        self.held.append(item)
        return [self.held.pop(0)] if len(self.held) > self.depth else []

    def flush(self) -> Iterable[Item]:
        out, self.held = self.held, []
        return out


class Sink(Stage):
    name = "sink"
    group = "encode"

    def __init__(self, delay: float = 0.0) -> None:
        self.seen: list[tuple[int, int, int]] = []
        self.delay = delay

    def process(self, item: Item) -> Iterable[Item]:
        if self.delay:
            time.sleep(self.delay)
        self.seen.append((item.index, item.pts, item.data))
        return [item]


class Boom(Stage):
    name = "boom"

    def __init__(self, at: int, phase: str = "process") -> None:
        self.at, self.phase, self.torn_down = at, phase, False

    def process(self, item: Item) -> Iterable[Item]:
        if self.phase == "process" and item.index == self.at:
            raise ValueError(f"bad frame {item.index}")
        return [item]

    def flush(self) -> Iterable[Item]:
        if self.phase == "flush":
            raise ValueError("flush exploded")
        return ()

    def teardown(self) -> None:
        self.torn_down = True


def test_matches_sequential_with_reordering() -> None:
    seq_sink, ov_sink = Sink(), Sink()
    Executor(Src(30), [Hold(3), Add("a"), seq_sink]).run("sequential")
    stats = Executor(Src(30), [Hold(3), Add("a"), ov_sink], queue_depth=2).run("overlapped")
    assert ov_sink.seen == seq_sink.seen
    assert stats.frames_out == 30 and stats.mode == "overlapped"
    assert "queue_wait" in stats.group_s and len(stats.queue_stats) == 3


def test_back_pressure_bounds_queue_depth() -> None:
    stats = Executor(Src(20), [Add("a"), Sink(delay=0.005)], queue_depth=2).run("overlapped")
    assert stats.frames_out == 20
    assert all(q.max_depth <= 2 for q in stats.queue_stats.values())


@pytest.mark.parametrize("phase", ["process", "flush"])
def test_error_preserves_cause_tears_down_and_releases(phase: str) -> None:
    pool: BufferPool[list[int]] = BufferPool(lambda: [0], 3)
    boom, a = Boom(7, phase), Add("a")
    ex = Executor(Src(50, pool), [a, boom, Sink()], pools=[pool])
    with pytest.raises(PipelineError, match=r"'boom' failed during") as e:
        ex.run("overlapped")
    assert isinstance(e.value.__cause__, ValueError)
    assert boom.torn_down and a.log == ["teardown"]
    assert pool.in_use == 0  # every lease released, none leaked


def test_source_error_is_reported() -> None:
    class Bad(Src):
        def items(self) -> Iterable[Item]:
            yield Item(0, 0, TB, 0)
            raise OSError("truncated")

    with pytest.raises(PipelineError, match="'source' failed during items") as e:
        Executor(Bad(1), [Sink()]).run("overlapped")
    assert isinstance(e.value.__cause__, OSError)


def test_cancel_flushes_everything_already_read() -> None:
    cancel = threading.Event()

    class CancelAt(Stage):
        name = "cancel_at"

        def process(self, item: Item) -> Iterable[Item]:
            if item.index == 5:
                cancel.set()
            time.sleep(0.001)
            return [item]

    sink = Sink()
    stats = Executor(Src(10_000), [CancelAt(), Hold(2), sink], cancel=cancel).run("overlapped")
    assert stats.cancelled and 6 <= stats.frames_out < 10_000
    assert [s[0] for s in sink.seen] == list(range(stats.frames_out))  # nothing lost or reordered


def test_pool_of_one_does_not_deadlock() -> None:
    pool: BufferPool[list[int]] = BufferPool(lambda: [0], 1)
    sink = Sink()
    Executor(Src(25, pool), [Add("a"), sink], queue_depth=1, pools=[pool]).run("overlapped")
    assert len(sink.seen) == 25 and pool.in_use == 0 and pool.stats.waits > 0


@pytest.mark.parametrize("seed", range(10))
def test_random_delays_keep_order_and_content(seed: int) -> None:
    sink = Sink()
    stages = [Add("a", 0.002, seed), Hold(2), Add("b", 0.002, seed + 1), sink]
    stats = Executor(Src(15), stages, queue_depth=1 + seed % 3).run("overlapped")
    assert stats.frames_out == 15
    assert sink.seen == [(i, i * 10, i + 2) for i in range(15)]


def test_tracer_receives_spans_and_counters() -> None:
    from vidpipe.obs.tracer import Tracer

    t = Tracer()
    Executor(Src(5), [Add("a"), Sink()], tracer=t).run("overlapped")
    phases = {e["ph"] for e in t.events}
    assert phases == {"X", "C"}


def test_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unknown execution mode"):
        Executor(Src(1), [Sink()]).run("turbo")
