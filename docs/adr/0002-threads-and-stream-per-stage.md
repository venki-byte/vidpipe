# ADR 0002: One process, one thread per stage, one CUDA stream per GPU stage

Status: accepted and implemented (`vidpipe.pipeline.overlap`). Tested with real CUDA streams on this GPU.

## Context
Overlapping decode, inference and encode needs concurrency. Python has the GIL, CUDA work is asynchronous, and the heavy parts (NVDEC/NVENC, cuDNN kernels, FFmpeg) release the GIL while they run.

## Decision
Threads in one process. Each stage runs `setup/process/flush/teardown` on its own thread (thread-affine resources such as codec sessions stay legal). A stage with `uses_gpu` gets its own `torch.cuda.Stream`. Hand-off rule: before an item enters the next queue, the producing stage synchronises its stream; the executor releases the consumed input's pool buffer only after that synchronise. Event-based hand-off (`record_event` / `stream.wait_event`) is the cheaper alternative, left for the Phase 6 study.

## Alternatives
- **Multiple processes.** Avoids the GIL but needs CUDA IPC to share frames, which defeats zero-copy and is fragile on Windows.
- **asyncio.** CUDA and codec calls are blocking; async buys nothing and hides stalls.
- **Single stream, many threads.** Serialises GPU work, so it cannot overlap.

## Consequences
- Correctness first: the per-hand-off synchronise costs some overlap. It is measurable (queue wait and the trace) and is the first thing the optimisation study revisits.
- Verified: the overlapped output is bit-identical to sequential for a two-stage GPU chain (`tests/gpu/test_gpu.py`).
