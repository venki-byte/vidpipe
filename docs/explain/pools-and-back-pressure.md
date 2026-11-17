# Pools and back-pressure (`vidpipe.pipeline.pool`, `queue`)

## How it works
A `BoundedQueue` blocks producers when full and consumers when empty. A `BufferPool` is a fixed set of preallocated buffers that blocks `acquire` when all are leased. Both record how long callers waited. Memory use is therefore a design-time constant: queue sizes times buffer size, not the length of the video.

## Why it is built this way
Offline processing must not drop frames, so the only safe response to a slow stage is to make the stages before it wait. Preallocation moves an out-of-memory failure to start-up and keeps the allocator from fragmenting on a 4 GB card. Wait-time metrics turn "the pipeline is slow" into "this pool is too small".

## What breaks if done the obvious way
- Unbounded queues: memory grows with the video until the card is full.
- Allocating a tensor per frame: slow, and peak memory is unknown in advance.
- Releasing a buffer twice: the pool then holds the same buffer twice and two stages write into it. `release` is idempotent for exactly this reason.
- A pool of size 1 with a producer that acquires before the consumer releases the previous one deadlocks if the stage holds two buffers; the pool-of-one stress test guards the supported case.

## Interview questions
1. **How do you size a pool?** `1 (being written) + queue depth + frames the consumer holds`. It is a hypothesis; the Phase 6 experiment measures the effect of one fewer.
2. **What is the difference between `close` and `abort`?** `close` is end of stream, consumers drain; `abort` is an emergency stop that wakes everyone and hands back the leftover items to release.
3. **How would you detect a leaked buffer?** `in_use` must be zero after a run; every stress test asserts it, and `PoolExhausted` with a timeout names the pool.
4. **Why record wait time rather than just size generously?** On 4 GB there is no slack; the wait metric shows the smallest size that does not stall.
5. **Why return leftover items from `abort`?** Items inside a queue may own pool buffers; if nobody releases them, the pool is permanently short.
