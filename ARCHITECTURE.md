# Architecture

vidpipe runs one job (decode, colour-convert, infer, convert back, encode) in five configurations built from one executor and one set of stage classes. The variants differ only in their YAML configuration (`configs/pipelines/`), so the benchmark isolates one idea per step.

## Data flow

```mermaid
flowchart LR
    F[(input file)] --> DM[DecodeSource<br/>PyAV CPU or NVDEC]
    DM -->|queue| CVT[ToRgbStage<br/>NumPy ref, Torch ops<br/>or fused CuPy kernel]
    CVT -->|queue + pool| INF[InferStage<br/>Torch, ONNX Runtime<br/>or TensorRT]
    INF -->|queue + pool| BCK[ToNv12Stage<br/>NumPy, Torch ops<br/>or fused kernel]
    BCK -->|queue| ENC[EncodeStage<br/>libx264/libx265 or NVENC]
    ENC --> O[(output file, original pts)]
    subgraph observe [Observability]
      TR[Tracer: Chrome trace]
      NV[NvmlSampler: utilisation, power, temperature, codec engines]
      CL[SyncClock / CUDA events: stage timers]
    end
```

In variants C, D and E only compressed packets cross between host and device: NVDEC writes into GPU memory, the frame stays a CUDA tensor through conversion and inference, and NVENC reads it back from GPU memory.

| Variant | Decode | To RGB | Inference | To NV12 | Encode | Execution |
| --- | --- | --- | --- | --- | --- | --- |
| A | PyAV | NumPy float32, pageable upload | Torch FP32 | NumPy | libx265 | sequential |
| B | PyAV | uint8 pinned upload, Torch ops | Torch FP16 | Torch ops + download | libx265 | sequential |
| C | NVDEC | Torch ops | ONNX Runtime CUDA FP16, IO binding | Torch ops | NVENC | sequential |
| D | NVDEC | Torch ops | TensorRT FP16 | Torch ops | NVENC | sequential |
| E | NVDEC | Torch ops | TensorRT FP16 | Torch ops | NVENC | overlapped |

## Modules

| Module | Role |
| --- | --- |
| `config` | typed pipeline configs (pydantic), resolution presets, paths |
| `io.decode`, `io.encode`, `io.mux` | PyAV decode and encode, packet muxing, chunk concatenation without re-encoding |
| `io.nvcodec` | NVDEC decoder and NVENC encoder (PyNvVideoCodec), explicit pitch and timestamp handling |
| `color` | colour spec, NumPy reference, Torch ops, fused CuPy kernels (CUDA C in `kernel_src.py`) |
| `models` | `SRVGGNetCompact`, `Identity`, pinned weights, ONNX export, INT8 Q/DQ study |
| `runners` | `Runner` protocol; `TorchRunner`, `OrtRunner` (CUDA or TensorRT EP, IO binding), `TrtRunner` (cached engines) |
| `pipeline` | `Stage`, `BoundedQueue`, `BufferPool`, `Executor` (sequential and overlapped), stages, builder, chunked resume |
| `obs` | tracer, GPU-correct timers, NVML sampler, environment and power capture |
| `bench` | matrix, harness, statistics, results schema v1, model-only benchmark |
| `quality` | PSNR, SSIM, frame and timestamp checks, video comparison |
| `report` | tables, charts, generated README block |
| `doctor`, `cli`, `cuda_setup` | machine checks, commands, CUDA scheduling mode |

## Ownership

Every `Item` and every buffer behind it has one owner at a time. A stage owns an item while `process` runs. Items returned by a stage pass to the executor, then to the next stage through a queue. A pool buffer is leased to one holder; the **executor** releases a consumed input after the stage returns and, in overlapped mode, after that stage's CUDA stream is synchronised (ADR 0004). Releasing twice is a no-op. On error or cancellation, queues return their leftover items and the executor releases them; pools are aborted so no thread stays blocked. Decoder surfaces belong to NVDEC and are copied into caller-owned tensors immediately; NVENC never keeps a reference to an input after `encode` returns.

## Threading and streams

Sequential mode: one thread, depth-first; with `SyncClock` every GPU stage is bracketed by a synchronise, so stage times add up to wall time. Overlapped mode: one thread per stage including the source, bounded queues between them, one CUDA stream per GPU stage, and a stream synchronise at every hand-off (ADR 0002). A stage's `setup`, `process`, `flush` and `teardown` all run on its own thread. The first exception aborts every queue and pool, all threads join, every set-up stage is torn down, and the caller receives `PipelineError` chained to the original exception. The CLI uses blocking CUDA synchronisation so waiting threads sleep instead of spinning (ADR 0008).

## Cancellation and resume

Ctrl-C sets a cancel event: the source stops reading, everything already read flushes through, and the encoder finalises so the partial file plays. `run --chunk-frames N` splits the input at key frames, records each finished chunk (path, frame count, SHA-256) in an atomically written checkpoint, and concatenates the chunks without re-encoding, keeping absolute timestamps. A restart redoes only unfinished or altered chunks; a hard-kill test proves it on a real 1080p clip.

## Process-level runtime layout

PyTorch (CUDA 12.6), ONNX Runtime (CUDA 13), TensorRT 11 (native runner) and TensorRT 10 (ORT's TensorRT EP) share one process; their libraries have distinct names. Import order and preloading rules are in ADR 0009 and `docs/blockers.md`.

## Correctness before speed

Every GPU operation has a CPU reference and a test with a stated tolerance: colour conversion (Torch ops and kernels against NumPy), decoding (NVDEC against PyAV), runners (ORT and TensorRT against PyTorch), and the full pipeline (identity acceptance suite, variant E byte-identical to D). Results are written as versioned JSON (`results/`), and the README results block is generated from them by `vidpipe report`; nothing in it is typed by hand (ADR 0007).

## Decisions

ADRs 0001 to 0010 in `docs/adr/`. Explanations for study in `docs/explain/`.
