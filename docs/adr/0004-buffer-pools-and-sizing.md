# ADR 0004: Fixed-size buffer pools with wait-time metrics

Status: accepted and implemented (`vidpipe.pipeline.pool`).

## Context
Allocating a GPU buffer per frame is slow and, on 4 GB, unsafe: the allocator cache grows with the number of live buffers.

## Decision
A `BufferPool` creates all buffers up front. `acquire` blocks when none is free (a second back-pressure path) and records the wait. A buffer is owned by exactly one `PoolLease` at a time; `release` is idempotent. The executor, not the stage, releases a consumed input after the stage returns (and after its stream is synchronised). On error the executor aborts the pools so blocked `acquire` calls wake.

Sizing rule for the hand-off from producer P to consumer C: `1 (P writing) + queue depth + frames C holds at once`. `build.py` uses `queue_depth + 2` for the overlapped variant. One fewer still works but stalls P.

## Alternatives
- **Allocate per frame and rely on torch's caching allocator.** Simple, but peak memory is not known in advance and a faster producer allocates without bound.
- **Unbounded free list.** Same problem.

## Consequences
- Peak VRAM is known at start-up, so an out-of-memory error happens before the first frame.
- A pool that is too small shows up as `wait_s` in the pool stats, not as a mystery slowdown.
- The rule is a hypothesis until the pool-size experiment (Phase 6) measures it; no result is claimed yet.
