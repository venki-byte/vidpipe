# Architecture

vidpipe runs one job (decode, colour-convert, infer, convert back, encode) in five configurations built from one executor and one set of stage classes. This document describes the structure as implemented. Anything not yet built is marked **pending**.

## Data flow

```mermaid
flowchart LR
    F[(input file)] --> DM[Decode source<br/>CPU PyAV now; NVDEC pending]
    DM -->|queue + pool| CVT[ToRgbStage<br/>NumPy ref / Torch ops; fused kernel pending]
    CVT -->|queue + pool| INF[InferStage<br/>TorchRunner; ORT and TensorRT pending]
    INF -->|queue + pool| BCK[ToNv12Stage]
    BCK --> ENC[EncodeStage<br/>CPU libx265/libx264; NVENC pending]
    ENC --> O[(output file)]
    subgraph observe [Observability]
      TR[Tracer: Chrome trace]
      NV[NvmlSampler: nvidia-smi / NVML]
      CL[SyncClock: stage timers]
    end
```

Only the variants A and B (CPU decode and encode, PyTorch on the GPU) are runnable today. Variants C, D, E raise `NotAvailableError` naming the missing component; there is no silent fallback.

## Modules

| Module | Role | State |
| --- | --- | --- |
| `config` | typed pipeline configs, presets, paths | done |
| `io.decode / encode / mux` | PyAV decode, encode, packet mux, chunk concat | written, not executed (PyAV missing) |
| `color` | spec, NumPy reference, Torch ops | done and GPU-tested; fused kernel pending |
| `models` | `SRVGGNetCompact`, `Identity`, weights, ONNX export | done; export untested (needs onnx) |
| `runners` | `Runner` protocol, `TorchRunner` | Torch done; ORT, TensorRT pending |
| `pipeline` | `Stage`, `BoundedQueue`, `BufferPool`, `Executor` (sequential and overlapped), chunking, builder | done |
| `obs` | tracer, timers, NVML sampler, environment, power | done |
| `bench` | matrix, harness, stats, results schema | done; no real run yet |
| `report` | tables, charts, README block | done; charts untested (matplotlib missing) |
| `quality` | PSNR, SSIM, frame and timestamp checks | done |
| `doctor`, `cli` | machine check, commands | done; four checks fail on purpose |

## Ownership

Every `Item` and every buffer behind it has one owner at a time. A stage owns an item while `process` runs. Items returned by a stage pass to the executor, then to the next stage through a queue. A pool buffer is leased to one holder; the **executor** releases a consumed input after the stage returns and, in overlapped mode, after that stage's CUDA stream is synchronised (ADR 0004). Releasing twice is a no-op. On error or cancellation, queues return their leftover items and the executor releases them; pools are aborted so no thread stays blocked.

## Threading model

Sequential mode: one thread, depth-first, stage times add up to wall time (used for the stage breakdown). Overlapped mode: one thread per stage including the source, bounded queues between them, one CUDA stream per GPU stage, and a stream synchronise at every hand-off (ADR 0002). A stage's `setup`, `process`, `flush` and `teardown` all run on its own thread. The first exception aborts every queue and pool, all threads join, every set-up stage is torn down, and the caller receives `PipelineError` chained to the original exception.

## Cancellation and resume

Ctrl-C sets a cancel event: the source stops reading, everything already read flushes through, and the encoder finalises so the partial file plays. For long jobs, `run --chunk-frames N` splits at key frames, checkpoints each finished chunk (path, frame count, SHA-256, written atomically), and concatenates without re-encoding. A restart redoes only unfinished or altered chunks. Tested with fakes; the real end-to-end resume test needs PyAV and clips.

## Correctness before speed

Every GPU operation has a CPU reference and a test with a stated tolerance. Results are written as versioned JSON (`results/`), and the README results block is generated from them by `vidpipe report`; nothing in it is typed by hand (ADR 0007).

## Decisions

ADRs 0001 to 0007 in `docs/adr/`. Explanations for study in `docs/explain/`.
