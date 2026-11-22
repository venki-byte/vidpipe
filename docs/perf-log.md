# Performance log

Each entry is one experiment: hypothesis, the change, before and after from the harness, decision. Figures are medians across runs with 95% bootstrap intervals in brackets, copied from the results files named in each entry; all were produced by `scripts/run_benchmarks.sh` from commit `39924a4`. Negative and neutral results are kept.

**Conditions.** RTX 3050 Ti Laptop (4 GB), driver 592.00, mains power, every run in a fresh worker process after an idle-GPU check, runs interleaved, blocking CUDA synchronisation unless stated. GPU-heavy runs reported the GPU's own power-cap and often thermal throttle bits (84-92 °C); every row of every results file records them. No run in these files was flagged contended. Results from different files are separate sessions: on this laptop differences under about 5% between files are not meaningful (Phase 5); comparisons below are within one file unless stated.

## 1. Where variant A loses its time: upload and conversion location
- **Hypothesis.** A spends most of its frame in host-side colour conversion and a float32 pageable upload; uploading uint8 from pinned memory and converting on the GPU removes most of it.
- **Change.** `preprocess: numpy_f32_pageable` -> `torch_u8_pinned` (`experiments/A_pinned`). In the builder this also moves the post-model RGB -> NV12 conversion from NumPy to the GPU; the stage breakdown separates the two effects.
- **Source.** `results/20261122T152334Z-exp-upload.json` (srvgg_x4, p540, FP32 model in both).
- **Result.** 0.84 [0.79-0.85] -> 2.54 [2.50-2.55] fps (3.0x). `to_rgb` 68.0 -> 3.9 ms per frame; `to_nv12` (the 3840x2160 output) 784.8 -> 16.2 ms; `infer` 326.9 -> 358.3 ms.
- **Decision.** Keep (this is variant B's design). The upload and input conversion were worth 64 ms per frame; the dominant cost in A was converting the 4K output back to NV12 in float64 NumPy (785 ms of a 1190 ms frame). The `infer` increase was not investigated further; it is within the same session and may reflect GPU clock state while the GPU also runs the conversions.

## 2. ONNX Runtime through NumPy vs IO binding
- **Hypothesis.** Feeding ORT NumPy arrays costs a host round trip per frame (3.1 MB in, 49.8 MB out at FP16); binding device pointers removes it.
- **Change.** `OrtRunner(io_binding=False)` vs the default, same session options (model-only, so nothing else differs).
- **Source.** `results/20261122T143703Z-model-only-srvgg_x4-p540-fp16.json`.
- **Result.** 4.43 [4.3-4.6] fps, p50 224.1 ms -> 4.76 [4.7-4.9] fps, p50 209.4 ms: IO binding saves 14.7 ms per frame (6.6%). Outputs identical (63.8 dB vs FP32 for both).
- **Decision.** Keep IO binding (variant C). The saving is fixed per frame, so its share grows as the model gets faster; at TensorRT's 86 ms the same 14.7 ms would be about 17% (an estimate, not measured).

## 3. ONNX Runtime CUDA vs ONNX Runtime TensorRT EP vs native TensorRT
- **Hypothesis.** TensorRT's fused, FP16 tensor-core kernels beat ORT's CUDA provider; native TensorRT avoids EP overhead.
- **Change.** Runner only (model-only, FP16 graph, p540, batch 1).
- **Source.** `results/20261122T143703Z-model-only-srvgg_x4-p540-fp16.json`.
- **Result.** ORT CUDA 4.76 [4.7-4.9] fps (p50 209.4 ms); ORT TensorRT EP 8.83 [8.7-8.9] (115.3 ms); native TensorRT 11.73 [11.6-11.8] (86.4 ms). Native TensorRT is 2.46x ORT CUDA and 1.33x the TensorRT EP. PSNR against PyTorch FP32: ORT CUDA 63.8 dB, both TensorRT paths 53.5 dB.
- **Decision.** Variants D and E use native TensorRT. Why the EP is slower was not investigated; candidates are TensorRT 10 (the EP's build) vs 11, and default builder settings.

## 4. FP32 vs FP16, with quality
- **Hypothesis.** FP16 doubles math throughput on Ampere tensor cores with negligible quality loss for this model.
- **Change.** Precision only (model-only, p540).
- **Source.** `...-p540-fp32.json` vs `...-p540-fp16.json` (model-only).
- **Result.** PyTorch 2.81 -> 4.85 fps (1.73x); ORT 2.77 -> 4.76 (1.72x); TensorRT 3.44 -> 11.73 (3.41x). Quality against PyTorch FP32: PyTorch and ORT FP16 63.8 dB; TensorRT FP16 53.5 dB; TensorRT FP32 70.1 dB (it uses TF32 tensor cores). All outputs finite.
- **Decision.** FP16 everywhere from variant B on. 53.5 dB is far above visible difference for an 8-bit output.

## 5. PyTorch-op colour conversion vs the fused CuPy kernel
- **Hypothesis.** The conversion is memory-bound; the Torch-op version makes several passes with float32 temporaries, the fused kernel one pass, so the kernel should be several times faster.
- **Change.** `preprocess: torch_gpu` -> `kernel_gpu` (`experiments/D_kernel`); both conversions switch.
- **Source.** `results/20261122T153207Z-exp-color.json`, roofline file below.
- **Result.** Identity 1080p: 111.6 [110.6-114.4] -> 373.5 [369.4-380.3] fps (3.35x); `to_rgb` 3.56 -> 0.28 ms, `to_nv12` 3.66 -> 0.29 ms. srvgg_x4 p540: 9.77 [9.55-9.79] -> 11.31 [11.22-11.46] fps (+16%); `to_nv12` on the 4K output 14.81 -> 0.80 ms. Microbenchmark at 1080p: Torch ops reach 4.4 GB/s of useful traffic, the kernels 76 GB/s (to RGB) and 99 GB/s (to NV12).
- **Decision.** Keep. With the kernel, D with srvgg_x4 runs at 96% of the model-only TensorRT ceiling (11.31 vs 11.73 fps). The standard variants C-E still use Torch ops, because their definition (and the matrix results) predate the kernel; making the kernel their default is the next change, to be measured as its own experiment.

## 6. Sequential vs overlapped execution, and queue depth
- **Hypothesis.** A thread and stream per stage hides decode, conversion and encode behind inference; deeper queues absorb jitter.
- **Change.** `execution: sequential` (D) -> `overlapped` (E); then `queue_depth` 1, 2 (E), 4.
- **Source.** `results/20261122T154939Z-exp-overlap.json`.
- **Result.** Identity 1080p: D 111.8 [108.5-113.0] -> E 130.0 [127.5-130.8] fps (+16%). srvgg_x4 p540: 9.75 [9.73-9.88] -> 10.04 [10.03-10.07] (+3%). Queue depth 1/2/4: identity 128.5 / 130.0 / 131.4; srvgg_x4 10.07 / 10.04 / 10.07: no effect beyond noise.
- **Decision.** Keep overlap; keep depth 2 (neutral result recorded). The stage busy times explain the small gain with srvgg_x4: overlapped, `infer` rises from 83.4 to 99.5 ms and `to_rgb` from 1.5 to 36.0 ms because the stages now share the GPU at the same time. Overlap hides host work; it cannot add GPU capacity, and this model saturates the GPU.

## 7. Batch size 1, 2, 4
- **Hypothesis.** Batching amortises launch overhead and fills the GPU better.
- **Change.** Batch size (TensorRT FP16, p540, model-only; profile max batch matches).
- **Source.** `...-p540-fp16.json` (batch 1), `...-p540-fp16-b2.json`, `...-p540-fp16-b4.json`.
- **Result.** 11.73 -> 12.6 [12.2-12.8] (batch 2) -> 12.6 [12.6-12.6] fps (batch 4): +7%, then flat, for about 2.0 and 2.4 GB of extra memory.
- **Decision.** Stay at batch 1 (near-neutral result, recorded). The roofline (below) shows why: at batch 1 the engine already reaches the measured FP16 math ceiling.

## 8. INT8 (Q/DQ), sensitivity scan, mixed precision
- **Hypothesis.** INT8 tensor cores double throughput again at an acceptable quality cost; keeping the most sensitive layers in higher precision recovers quality.
- **Change.** Static Q/DQ quantisation (symmetric, per-channel weights, Conv only, biases in float), calibrated on 48 crops from the test clips; mixed variant keeps the 8 most sensitive convolutions in float (percentile calibration).
- **Sources.** `results/int8/*.json` (quality on held-out image crops), `...-p540-fp16.json` (speed; PSNR there is on uniform noise, a harsher input).
- **Result.** Speed: FP16 11.73 fps; full INT8 6.89 [3.3-6.9]; mixed 5.81 [2.7-5.8] (the first run of each built its engine in the same process under memory pressure, hence the low bound). Quality on image crops: MinMax full INT8 26.19 dB, percentile full INT8 31.76 dB, percentile mixed 33.73 dB, against FP16's 53.5 dB.
- **Decision.** Rejected: slower *and* much lower quality on this model (negative result, kept). Why slower: the Q/DQ graph quantises only convolution inputs, so activations return to FP32 between layers and PReLU and the residual run in FP32, while FP16 already runs at the math ceiling. A genuine INT8 gain would need the whole chain to stay in INT8 and quantisation-aware training to recover quality.

## 9. NVENC preset
- **Hypothesis.** The encoder preset trades encode time for quality; a faster preset raises end-to-end FPS.
- **Change.** `encoder_preset`: driver default vs P1 (fastest) vs P7 (slowest), variant D identity 1080p.
- **Source.** `results/20261122T155347Z-exp-preset.json`.
- **Result.** 112.4 [110.6-114.3] / 112.6 [112.2-113.6] / 111.1 [110.8-112.2] fps: no difference beyond noise; `encode` stays about 0.6 ms of a 9 ms frame.
- **Decision.** No change (neutral result, recorded). NVENC runs asynchronously on its own engine and is not on the critical path here.

## 10. Spin-wait vs blocking CUDA synchronisation
- **Hypothesis.** Blocking synchronisation frees the CPU core that spin-waiting burns, at a small latency cost per wait.
- **Change.** `VIDPIPE_SYNC_MODE=spin` vs `blocking` (two files, minutes apart).
- **Sources.** `results/20261122T155626Z-exp-sync.json` (spin), `results/20261122T155904Z-exp-sync.json` (blocking); CPU evidence from a synchronised-matmul microbenchmark (cpu/wall 1.00 spin vs 0.04 blocking) and the identity suite's CPU check.
- **Result.** D identity 1080p: spin 116.9 [105.1-117.2] vs blocking 112.2 [108.5-112.8] fps (about -4% with blocking; p50 8.46 vs 8.87 ms). E: 127.8 [126.9-128.6] vs 129.3 [128.4-129.6] (no loss).
- **Decision.** Keep blocking as the CLI default (ADR 0008): about 4% of sequential throughput buys a free CPU core; the overlapped variant loses nothing. The 4% is near the between-session noise floor, so it is an upper estimate.

## 11. From the stage data: what remains in each variant
- **Source.** `results/20261122T134807Z-quick.json` and the experiment files.
- **B**: with the GPU doing conversion and inference, the CPU encoder (libx265) is the largest stage at 1080p identity (17.6-21.3 ms of a 33-37 ms frame).
- **C vs D**: identical except for the runner; with srvgg_x4 `infer` is 203-206 ms vs 81-82 ms, all of the difference.
- **D**: with Torch-op conversion, converting the 4K output back to NV12 is the second-largest stage at p540 (14.7 ms of a 100 ms frame); the fused kernel removes it (experiment 5), leaving about 3.8 ms per frame outside inference (88.4 ms frame, 84.6 ms `infer`).
- **Next experiments (not measured):** fused kernel as the default for C-E; fused kernel with overlap; CUDA-event hand-off instead of a host synchronise between streams.

## Roofline note
Measured on this machine (`results/roofline/20261122T155909Z-roofline.json`): device-to-device copy bandwidth **178.6 GB/s**; FP16 matmul **14.59 TFLOPS**; FP32 matmul (TF32 off) **4.39 TFLOPS**; FP16 ridge point **81.7 FLOP/byte**.

- **The model is compute-bound.** SRVGGNetCompact at p540 needs 1253.5 GFLOP per frame; its minimum activation traffic is 4.43 GB per frame (each convolution reads its input and writes its output once in FP16), so its arithmetic intensity is about 283 FLOP/byte, well right of the ridge. At TensorRT's 86.4 ms per frame it achieves 14.51 TFLOPS: 99.5% of the measured FP16 matmul ceiling. Memory-side work (fusion, layouts, batching) cannot speed it up materially, which experiments 7 and 8 confirm; only less arithmetic would (a smaller model, sparsity, or end-to-end INT8).
- **The colour conversion is memory-bound.** About 21 FLOPs per pixel against 7.5 bytes of unavoidable traffic per pixel (NV12 in, FP16 RGB out): about 2.8 FLOP/byte, far left of the ridge. At 1080p the fused kernels move their bytes at 76 GB/s and 99 GB/s (43% and 56% of the measured bandwidth) while doing about 0.2 TFLOPS of arithmetic; the Torch-op version reaches 4.4 GB/s of useful traffic because it reads and writes float32 intermediates several times. The 3.35x end-to-end gain in experiment 5 is the memory-bound prediction borne out.
