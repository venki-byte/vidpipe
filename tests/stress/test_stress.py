"""Stress scenarios from PLAN Phase 4, each repeated STRESS_REPEATS times (default 50)."""

from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Iterable
from fractions import Fraction

import pytest

from vidpipe.pipeline.executor import Executor, PipelineError
from vidpipe.pipeline.pool import BufferPool
from vidpipe.pipeline.stage import Item, Source, Stage

REPEATS = int(os.environ.get("STRESS_REPEATS", "50"))
TB = Fraction(1, 30)
N = 40


class Src(Source):
    name = "src"

    def __init__(self, pool: BufferPool[list[int]]) -> None:
        self.pool = pool

    def items(self) -> Iterable[Item]:
        for i in range(N):
            yield Item(i, i, TB, i, self.pool.acquire())


class Jitter(Stage):
    def __init__(self, name: str, rng: random.Random, raise_at: int | None = None) -> None:
        self.name, self.rng, self.raise_at = name, rng, raise_at

    def process(self, item: Item) -> Iterable[Item]:
        time.sleep(self.rng.random() * 0.0008)
        if item.index == self.raise_at:
            raise RuntimeError(f"injected failure at {item.index}")
        return [item.derive(item.data, item.lease)]


class Sink(Stage):
    name = "sink"

    def __init__(self, stall_at: int | None = None) -> None:
        self.seen: list[int] = []
        self.stall_at = stall_at

    def process(self, item: Item) -> Iterable[Item]:
        if item.index == self.stall_at:
            time.sleep(0.2)  # scaled-down "encoder stalls at a segment boundary"
        self.seen.append(item.index)
        return [item]


def _build(
    seed: int, pool_size: int, raise_at: int | None = None, stall_at: int | None = None
) -> tuple[Executor, BufferPool[list[int]], Sink]:
    rng = random.Random(seed)
    pool: BufferPool[list[int]] = BufferPool(lambda: [0], pool_size)
    sink = Sink(stall_at)
    ex = Executor(
        Src(pool),
        [Jitter("a", rng), Jitter("b", rng, raise_at), sink],
        queue_depth=1 + seed % 3,
        pools=[pool],
    )
    return ex, pool, sink


@pytest.mark.parametrize("seed", range(REPEATS))
def test_random_delays_pool_of_one(seed: int) -> None:
    ex, pool, sink = _build(seed, pool_size=1)
    ex.run("overlapped")
    assert sink.seen == list(range(N)) and pool.in_use == 0


@pytest.mark.parametrize("seed", range(REPEATS))
def test_stage_raises_on_frame_n(seed: int) -> None:
    before = threading.active_count()
    ex, pool, _ = _build(seed, pool_size=2 + seed % 3, raise_at=5 + seed % 20)
    with pytest.raises(PipelineError):
        ex.run("overlapped")
    assert pool.in_use == 0
    assert threading.active_count() <= before  # no leaked threads


@pytest.mark.parametrize("seed", range(max(1, REPEATS // 10)))
def test_sink_stalls_without_losing_frames(seed: int) -> None:
    ex, pool, sink = _build(seed, pool_size=2, stall_at=10)
    ex.run("overlapped")
    assert sink.seen == list(range(N)) and pool.in_use == 0
