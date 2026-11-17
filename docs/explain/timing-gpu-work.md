# Timing GPU work (`vidpipe.obs.timers`)

## How it works
`SyncClock` times CPU stages with `perf_counter` and GPU stages with a `torch.cuda.synchronize()` before starting and before stopping, so the interval holds the CPU work plus all GPU work the stage queued. `CudaEventTimer` records CUDA events on a stream and reads the GPU time between them later, without stalling the pipeline.

## Why it is built this way
CUDA calls return when work is queued. A timer around them measures how long it took to *submit*, and the real cost lands on whichever later call blocks. The synchronise makes stage times additive in sequential mode, which is what lets the stage times be compared with the frame time (the 5% acceptance test).

## What breaks if done the obvious way
Plain `perf_counter` around a GPU stage reports microseconds for a stage that runs for milliseconds, and charges the cost to the next stage (usually the download). A GPU test shows the synchronised time exceeds the unsynchronised time for the same work after warm-up. Also, the first call includes one-time initialisation (cuBLAS, cuDNN autotune): always warm up.

## Interview questions
1. **What does each timer include?** `SyncClock`: CPU work, queued GPU work and the sync. `CudaEventTimer`: GPU execution between two events only.
2. **When can you not use `SyncClock`?** In overlapped runs: synchronising serialises the stages. Use events and the trace.
3. **Why discard warm-up frames?** First-use initialisation, cache population and clock ramp-up are not steady state.
4. **How does NVML sampling relate?** It reports utilisation, power, temperature and codec engines at 2 Hz here; it cannot time individual frames.
5. **Why report the median and p95, not the mean?** One stall (a throttle, a GC pause) moves the mean; the median ignores it and p95 exposes it.
