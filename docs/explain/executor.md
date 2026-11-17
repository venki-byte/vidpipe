# The executor (`vidpipe.pipeline.executor`, `overlap`)

## How it works
A pipeline is a `Source` plus a list of `Stage` objects. `Executor.run("sequential")` pushes each item depth-first through every stage on the caller's thread. `run("overlapped")` starts one thread per stage with a bounded queue between them; the last stage is the sink. Items carry an index, a pts, a time base, a payload and an optional pool lease. After the input ends, `flush` cascades stage by stage (a decoder or encoder may hold frames back), then `teardown` runs on each stage's own thread.

## Why it is built this way
- One executor and one set of stage classes means the five variants differ only by configuration, so the benchmark isolates one idea at a time.
- The executor, not the stage, releases a consumed input's pool buffer, after the stage's CUDA stream is synchronised. That rule makes buffer reuse safe without every stage reasoning about streams.
- The first exception anywhere aborts every queue and pool, so no thread stays blocked; all threads join; every set-up stage is torn down on its own thread; the caller gets `PipelineError` chained to the original exception.

## What breaks if done the obvious way
- Ending a stream with a sentinel in `queue.Queue`: a producer blocked on a full queue never sees it when the consumer has died, so the program hangs instead of failing.
- Forgetting `flush`: the last few frames are lost and the file is shorter than the input (the frame-count check exists for this).
- Timing GPU stages with `perf_counter` only: it measures submission, not execution (see `timing-gpu-work.md`).
- Releasing a pool buffer while the consumer's GPU work is still queued: the producer overwrites data being read, and the corruption is intermittent.

## Interview questions
1. **Why a thread per stage rather than processes?** Frames stay in one CUDA context and one address space, so hand-off is a pointer, not an IPC copy; the heavy calls release the GIL.
2. **What happens on Ctrl-C?** The first sets the cancel event: the source stops reading, everything already read flushes through, the encoder finalises, so the partial file plays. A second Ctrl-C raises.
3. **How do you guarantee no deadlock when a stage raises?** `abort()` on every queue and pool wakes all blocked threads; threads treat `QueueAborted`/`PoolAborted` as a quiet exit; the error is raised once, on the caller's thread.
4. **Why synchronise a stream at every hand-off?** It is the simplest rule that is obviously correct. Events would let the consumer wait on the GPU instead of the CPU, and are the first optimisation to measure.
5. **Why can overlapped output equal sequential output bit for bit?** Each stage does the same operations on the same data; only the timing differs, and the hand-off synchronise removes cross-stream races. A GPU test checks this.
