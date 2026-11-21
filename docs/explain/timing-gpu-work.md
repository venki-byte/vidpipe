# Timing GPU work (`vidpipe.obs.timers`, `vidpipe.cuda_setup`)

## How it works
`SyncClock` times CPU stages with `perf_counter` and GPU stages with a `torch.cuda.synchronize()` before starting and before stopping, so the interval holds the CPU work plus all GPU work the stage queued. `CudaEventTimer` records CUDA events on a stream and reads the GPU time between them later, without stalling the pipeline. The executor snapshots cumulative stage time at every frame completion, so the harness can take stage time over exactly the measured frames.

How the host waits matters too. By default CUDA spin-waits: a thread in `synchronize()` keeps a CPU core at 100%. `vidpipe.cuda_setup` switches the process to blocking synchronisation before the CUDA context exists (ADR 0008), and records the mode in every result.

## Why it is built this way
CUDA calls return when work is queued. A timer around them measures how long it took to *submit*, and the real cost lands on whichever later call blocks. The synchronise makes stage times additive in sequential mode, which is what lets the stage breakdown be compared with the frame time (within 5% is the acceptance test; measured within about 3%).

## What breaks if done the obvious way
- Plain `perf_counter` around a GPU stage reports microseconds for a stage that runs for milliseconds, and charges the cost to the next stage. A GPU test shows the synchronised time exceeds the unsynchronised time for the same work, after warm-up.
- Forgetting warm-up: the first call includes one-time initialisation (a GPU test failed on exactly this until a warm-up was added: cuBLAS initialisation inflated the "submission" time).
- Spin-wait synchronisation: the GPU pipeline saturated a CPU core while the GPU did the work (cpu/wall 1.00 in a microbenchmark, 0.04 with blocking sync).

## Interview questions
1. **What does each timer include?** `SyncClock`: CPU work, queued GPU work and the sync. `CudaEventTimer`: GPU execution between two events only.
2. **When can you not use `SyncClock`?** In overlapped runs: synchronising serialises the stages. Use events and the trace.
3. **Why discard warm-up frames?** First-use initialisation, cache population and clock ramp-up are not steady state.
4. **What does blocking synchronisation cost?** A slightly later wake-up after each wait; experiment 10 in `docs/perf-log.md` measures it end to end.
5. **Why report the median and p95, not the mean?** One stall (a throttle, a GC pause) moves the mean; the median ignores it and p95 exposes it.
