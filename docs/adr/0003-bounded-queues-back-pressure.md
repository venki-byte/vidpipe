# ADR 0003: Bounded queues with back-pressure, not latest-frame dropping

Status: accepted and implemented (`vidpipe.pipeline.queue`).

## Context
This is an offline job: every input frame must produce an output frame. A fast decoder in front of a slow model would otherwise fill memory with frames.

## Decision
A `BoundedQueue(maxsize)` between stages. `put` blocks when full, so a slow stage stalls its producers all the way back to the decoder; memory is bounded by queue sizes. Two ways to end: `close()` (normal end, consumers drain) and `abort()` (error or cancel: every blocked thread wakes with `QueueAborted`, leftover items are returned so their buffers can be released).

## Alternatives
- **`queue.Queue` plus sentinels.** No abort: if the consumer died, a producer blocked on a full queue never wakes. `Queue.shutdown` exists only from Python 3.13; this project supports 3.11-3.12.
- **Drop old frames.** Right for live video, wrong for offline processing: it loses frames.
- **Unbounded queues.** Memory grows with video length.

## Consequences
- Queue depth is a tuning parameter (default 2); Phase 6 measures it.
- Queue wait time is recorded per queue and reported as the `queue_wait` stage.
- Verified by stress tests: 50 repetitions each of random delays with a pool of one, an exception on frame N, and a stalled sink.
