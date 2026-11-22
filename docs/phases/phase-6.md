# Phase 6: Optimisation study: complete

## What was done
Eleven experiments, each one change measured with the harness from commit `39924a4`, logged in `docs/perf-log.md` with hypothesis, change, before/after with 95% intervals, source file and decision. A roofline note places the model and the colour conversion on measured ceilings.

| # | Experiment | Outcome |
| --- | --- | --- |
| 1 | Upload and conversion location (A vs A_pinned) | 3.0x; most of A's time was float64 NumPy RGB -> NV12 of the 4K output |
| 2 | ORT through NumPy vs IO binding | IO binding saves 14.7 ms per frame (6.6%) |
| 3 | ORT CUDA vs ORT TensorRT EP vs native TensorRT | 4.76 / 8.83 / 11.73 fps |
| 4 | FP32 vs FP16 | TensorRT 3.41x, PyTorch and ORT 1.7x; FP16 quality 53.5-63.8 dB vs FP32 |
| 5 | Torch-op vs fused colour kernel | 3.35x end to end at 1080p identity; +16% with srvgg_x4 |
| 6 | Sequential vs overlapped; queue depth | +16% identity, +3% srvgg_x4; queue depth neutral |
| 7 | Batch 1, 2, 4 | +7% at batch 2, then flat (near-neutral) |
| 8 | INT8 Q/DQ, sensitivity, mixed precision | **negative**: slower and much lower quality |
| 9 | NVENC preset | **neutral** |
| 10 | Spin vs blocking sync | blocking costs about 4% sequential throughput, frees a CPU core; kept |
| 11 | What remains per variant (stage data) | B is encoder-bound; D after the kernel is 96% of the model-only ceiling |

## Acceptance
| Criterion | Result |
| --- | --- |
| At least eight experiments logged | Met: eleven |
| At least two negative or neutral results kept | Met: INT8 (negative), NVENC preset (neutral), queue depth (neutral), batch size (near-neutral) |
| Roofline note: compute- vs memory-bound with evidence | Met: model at 283 FLOP/byte achieves 99.5% of the measured FP16 matmul ceiling (compute-bound); colour conversion at about 2.8 FLOP/byte moves 76-99 GB/s against 178.6 GB/s measured (memory-bound) |

## Decisions recorded
- ADR 0008 (blocking sync), 0010 (precision from network types).
- The standard variants were not changed after measurement, so the matrix results stay comparable; making the fused kernel the default for C-E is listed as the next experiment.

## Limits
- ORT's TensorRT EP runs TensorRT 10 while the native runner uses TensorRT 11; experiment 3 compares the two as shipped, not like for like.
- INT8 quality was measured on 12 held-out crops; speed on uniform-noise input. Neither proves anything about other models.
- Every GPU-heavy run reported power-cap or thermal throttle bits; the numbers describe this laptop in its sustained, hot state.
