"""BufferPool: reuse, blocking with wait metrics, idempotent release, abort, exhaustion."""

from __future__ import annotations

import threading
import time

import pytest

from vidpipe.pipeline.pool import BufferPool, PoolAborted, PoolExhausted


def _counter_factory() -> tuple[list[int], object]:
    made: list[int] = []

    def factory() -> bytearray:
        made.append(1)
        return bytearray(8)

    return made, factory


def test_buffers_are_created_up_front_and_reused() -> None:
    made, factory = _counter_factory()
    pool: BufferPool[bytearray] = BufferPool(factory, 2, "p")  # type: ignore[arg-type]
    assert len(made) == 2 and pool.free == 2
    a = pool.acquire()
    b = pool.acquire()
    assert a.buffer is not b.buffer and pool.in_use == 2
    first = a.buffer
    a.release()
    c = pool.acquire()
    assert c.buffer is first  # recycled, not reallocated
    assert len(made) == 2
    b.release()
    c.release()
    assert pool.in_use == 0
    assert pool.stats.acquires == 3 and pool.stats.max_in_use == 2 and pool.stats.waits == 0


def test_rejects_bad_size() -> None:
    with pytest.raises(ValueError, match="size >= 1"):
        BufferPool(lambda: 0, 0)


def test_release_is_idempotent() -> None:
    pool: BufferPool[int] = BufferPool(lambda: 0, 1)
    lease = pool.acquire()
    lease.release()
    lease.release()
    assert pool.free == 1  # not 2: a double release must not duplicate the buffer


def test_context_manager_releases() -> None:
    pool: BufferPool[bytearray] = BufferPool(lambda: bytearray(4), 1)
    with pool.acquire() as buf:
        buf[0] = 1
        assert pool.in_use == 1
    assert pool.in_use == 0


def test_acquire_blocks_and_records_wait() -> None:
    pool: BufferPool[int] = BufferPool(lambda: 0, 1)
    held = pool.acquire()
    got = threading.Event()

    def worker() -> None:
        pool.acquire().release()
        got.set()

    t = threading.Thread(target=worker)
    t.start()
    assert not got.wait(0.1)
    held.release()
    assert got.wait(2.0)
    t.join()
    assert pool.stats.waits == 1
    assert pool.stats.wait_s >= 0.09
    assert pool.stats.max_wait_s == pool.stats.wait_s


def test_exhaustion_times_out_with_a_useful_message() -> None:
    pool: BufferPool[int] = BufferPool(lambda: 0, 1, "rgb")
    lease = pool.acquire()
    with pytest.raises(PoolExhausted, match=r"pool 'rgb': all 1 buffers stayed in use"):
        pool.acquire(timeout=0.02)
    lease.release()


def test_abort_wakes_waiters() -> None:
    pool: BufferPool[int] = BufferPool(lambda: 0, 1)
    held = pool.acquire()
    errors: list[type] = []

    def worker() -> None:
        try:
            pool.acquire()
        except PoolAborted:
            errors.append(PoolAborted)

    t = threading.Thread(target=worker)
    t.start()
    time.sleep(0.05)
    pool.abort()
    t.join(2.0)
    assert errors == [PoolAborted]
    held.release()  # releasing after abort is still safe
    with pytest.raises(PoolAborted):
        pool.acquire()


def test_concurrent_use_never_exceeds_size_or_shares_a_buffer() -> None:
    size = 3
    pool: BufferPool[list[int]] = BufferPool(lambda: [0], size)
    violations: list[str] = []

    def worker() -> None:
        for _ in range(200):
            with pool.acquire() as buf:
                buf[0] += 1
                if buf[0] != 1:
                    violations.append("buffer shared by two holders")
                buf[0] -= 1

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20.0)
    assert violations == []
    assert pool.in_use == 0
    assert pool.stats.max_in_use <= size
    assert pool.stats.acquires == 8 * 200
