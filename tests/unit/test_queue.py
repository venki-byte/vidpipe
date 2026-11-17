"""BoundedQueue: FIFO order, back-pressure, close and abort semantics."""

from __future__ import annotations

import threading
import time

import pytest

from vidpipe.pipeline.queue import BoundedQueue, QueueAborted, QueueClosed


def test_fifo_and_stats() -> None:
    q: BoundedQueue[int] = BoundedQueue(3, "q")
    for i in range(3):
        q.put(i)
    assert len(q) == 3
    assert [q.get() for _ in range(3)] == [0, 1, 2]
    assert (q.stats.puts, q.stats.gets, q.stats.max_depth) == (3, 3, 3)


def test_rejects_bad_size() -> None:
    with pytest.raises(ValueError, match="maxsize >= 1"):
        BoundedQueue(0)


def test_put_blocks_when_full_until_get() -> None:
    q: BoundedQueue[int] = BoundedQueue(1)
    q.put(0)
    done = threading.Event()

    def producer() -> None:
        q.put(1)
        done.set()

    t = threading.Thread(target=producer)
    t.start()
    assert not done.wait(0.1)  # back-pressure: the producer is blocked
    assert q.get() == 0
    assert done.wait(2.0)
    t.join()
    assert q.get() == 1
    assert q.stats.put_wait_s >= 0.09


def test_get_blocks_until_put() -> None:
    q: BoundedQueue[str] = BoundedQueue(1)
    got: list[str] = []
    t = threading.Thread(target=lambda: got.append(q.get()))
    t.start()
    time.sleep(0.05)
    assert got == []
    q.put("x")
    t.join(2.0)
    assert got == ["x"]
    assert q.stats.get_wait_s >= 0.04


def test_close_lets_consumers_drain_then_raises() -> None:
    q: BoundedQueue[int] = BoundedQueue(4)
    q.put(1)
    q.put(2)
    q.close()
    assert q.closed
    assert q.get() == 1
    assert q.get() == 2
    with pytest.raises(QueueClosed):
        q.get()
    with pytest.raises(QueueClosed, match="put on closed"):
        q.put(3)


def test_close_wakes_blocked_getter() -> None:
    q: BoundedQueue[int] = BoundedQueue(1)
    errors: list[type] = []

    def consumer() -> None:
        try:
            q.get()
        except QueueClosed:
            errors.append(QueueClosed)

    t = threading.Thread(target=consumer)
    t.start()
    time.sleep(0.05)
    q.close()
    t.join(2.0)
    assert errors == [QueueClosed]


def test_abort_wakes_blocked_putter_and_returns_leftovers() -> None:
    q: BoundedQueue[int] = BoundedQueue(1)
    q.put(7)
    errors: list[type] = []

    def producer() -> None:
        try:
            q.put(8)
        except QueueAborted:
            errors.append(QueueAborted)

    t = threading.Thread(target=producer)
    t.start()
    time.sleep(0.05)
    assert q.abort() == [7]
    t.join(2.0)
    assert errors == [QueueAborted]
    assert q.abort() == []  # idempotent
    with pytest.raises(QueueAborted):
        q.get()
    with pytest.raises(QueueAborted):
        q.put(1)


def test_abort_wakes_blocked_getter() -> None:
    q: BoundedQueue[int] = BoundedQueue(1)
    errors: list[type] = []

    def consumer() -> None:
        try:
            q.get()
        except QueueAborted:
            errors.append(QueueAborted)

    t = threading.Thread(target=consumer)
    t.start()
    time.sleep(0.05)
    q.abort()
    t.join(2.0)
    assert errors == [QueueAborted]


def test_timeouts_name_the_stalled_side() -> None:
    q: BoundedQueue[int] = BoundedQueue(1, "enc_in")
    with pytest.raises(TimeoutError, match="producer has stalled"):
        q.get(timeout=0.02)
    q.put(1)
    with pytest.raises(TimeoutError, match=r"'enc_in' stayed full.*consumer has stalled"):
        q.put(2, timeout=0.02)
    assert q.get() == 1  # the item that timed out was not enqueued


def test_many_producers_and_consumers_lose_nothing() -> None:
    q: BoundedQueue[int] = BoundedQueue(2)
    n_producers, per_producer = 4, 250
    out: list[int] = []
    out_lock = threading.Lock()

    def producer(base: int) -> None:
        for i in range(per_producer):
            q.put(base + i)

    def consumer() -> None:
        while True:
            try:
                v = q.get()
            except QueueClosed:
                return
            with out_lock:
                out.append(v)

    producers = [threading.Thread(target=producer, args=(k * 1000,)) for k in range(n_producers)]
    consumers = [threading.Thread(target=consumer) for _ in range(3)]
    for t in (*producers, *consumers):
        t.start()
    for t in producers:
        t.join(10.0)
    q.close()
    for t in consumers:
        t.join(10.0)
    assert sorted(out) == sorted(k * 1000 + i for k in range(n_producers) for i in range(250))
    assert q.stats.max_depth <= 2
