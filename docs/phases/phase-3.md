# Phase 3: GPU decode, colour conversion, GPU encode: complete

## Built
- `vidpipe.io.nvcodec.NvDecoder`: NVDEC through PyNvVideoCodec 2.2.4. Frames arrive as two CUDA-array-interface plane views with explicit strides; they are copied (device to device, stride-aware) into a caller-owned `(H*3//2, W)` tensor. Drains decoder latency with an empty packet. 8-bit NV12 and 16-bit P016/P010.
- `vidpipe.io.nvcodec.NvEncoder`: NVENC, HEVC or H.264, B-frames off, pts mapped by order and checked against NVENC's frame counter, Annex-B packets muxed by `vidpipe.io.mux.Muxer` with the input time base and colour tags in the MP4 `colr` box. Checks the hardware minimum size.
- `vidpipe.color.kernels`: fused CuPy kernels (one pass each way, `long long` offsets), launched on torch's current stream. Selected with `preprocess: kernel_gpu`.
- Variants C (ORT), D (TensorRT) and E (TensorRT, overlapped) run end to end.
- `vidpipe.cuda_setup`: blocking CUDA synchronisation (ADR 0008).

## Acceptance: met
| Criterion | Evidence |
| --- | --- |
| NVDEC luma equals CPU decoder within 1 | `tests/gpu/test_nvcodec.py::test_nvdec_matches_cpu_decode_including_unaligned_widths` (widths 96, 100, 130; luma and chroma within 1) |
| Colour conversion (Torch ops and fused kernel) vs NumPy, bars and random, sizes not multiple of 16 | `tests/gpu/test_kernels.py` (38 tests: 4 matrix/range combinations, 18x26 to 1920x1080, FP32 < 1e-5, FP16 < 1e-3, to NV12 within 1 code), `tests/unit/test_color_torch_ops.py` |
| Hardware encoding really used | `tests/gpu/test_nvcodec.py::test_hardware_engines_are_really_used` (NVML decoder and encoder utilisation > 0) |
| 10-bit path to a correct RGB tensor | `tests/gpu/test_kernels.py::test_ten_bit_both_directions`, `tests/unit/test_io_pyav.py::test_ten_bit_round_trip_returns_p010_layout` |
| Identity suite, five tests, H.264 and HEVC at p1080 | `tests/gpu/test_identity_suite.py`: 20 checks pass (frames, timestamps, PSNR, colour bars, hardware use and CPU) |
| Variants C and D end to end with `srvgg_x4` at p540 | `tests/gpu/test_variants.py` (4K HEVC output, every timestamp identical to the input) |

## Measured while building (command output, 60 frames, D identity, 1080p)
- Luma PSNR against the input: testsrc2 37.75 dB minimum, smptehdbars 48.12 dB minimum. Without any codec the RGB clamp alone costs about 38 dB on testsrc2 (saturated colours outside the RGB cube). Thresholds: 36 dB and 46 dB.
- Colour bars: conversion alone within 3 RGB levels (the 8-bit quantisation bound); end to end p99.9 = 3 levels.
- NVDEC peak utilisation 8-29%, NVENC 30-39% during those runs; busiest CPU core reached 100% with spin-wait synchronisation, which led to ADR 0008.

## Decisions
ADR 0008 (blocking sync), ADR 0009 (CUDA 12/13 side by side). Metadata comes from one PyAV probe because the NVDEC demuxer reports colour as unspecified.

## What failed on the way (kept for the record)
- `Tensor.__dlpack__` cannot be passed to NVENC (positional stream argument); a plane-list adapter is used.
- Importing PyNvVideoCodec before torch breaks torch's CUDA DLL loading.
- NVENC's `colorspace` option did not reach the bitstream; tags are written by the muxer.
- The plan's "colour bars within 2 levels" is not attainable at 8-bit limited range; see `docs/blockers.md`.

## Left
Nothing for this phase. NVENC 10-bit encode is not implemented (8-bit output only); decoding 10-bit works.
