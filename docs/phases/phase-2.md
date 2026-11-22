# Phase 2: Models and runners: complete

## Built
- `SRVGGNetCompact` and `Identity` in-repo; the public Real-ESRGAN `realesr-general-x4v3.pth` (BSD-3-Clause) loads with every key matching and is pinned by SHA-256 in `assets/manifest.toml`; seeded random weights are a documented, recorded fallback.
- ONNX export with dynamic batch, height and width (FP32 and FP16); operators: 34 Conv, 33 PRelu, 1 DepthToSpace, 1 Resize, 1 Add, 1 Constant.
- `TorchRunner`, `OrtRunner` (CUDA or TensorRT EP, IO binding, provider asserted), `TrtRunner` (Python-API build, cache key per ADR 0005, bound tensor addresses, per-layer inspector report in `artifacts/reports/`).
- Model-only benchmark (`vidpipe bench-model`) and the INT8 study (`vidpipe int8`).

## Acceptance
| Criterion | Result | Evidence |
| --- | --- | --- |
| Stored output hash for the real weights | Met | `tests/unit/test_real_weights.py` |
| ONNX verified against PyTorch at two other shapes | Met | `tests/unit/test_weights_fetch_export.py::test_onnx_export_and_verify_at_other_shapes` (24x40 and 32x32, max error < 1e-4) |
| All runners agree (FP32 tolerance, FP16 PSNR) | Met | `tests/gpu/test_runners.py`: FP32 within 5e-3 (TensorRT uses TF32, measured 2.5e-3), FP16 > 45 dB. Benchmark input at p540: TensorRT FP32 vs PyTorch FP32 70.1 dB, ORT FP32 bit-identical; FP16 PyTorch and ORT 63.8 dB, TensorRT 53.5 dB |
| A TensorRT engine for p540 builds and runs inside the budget | Met | builder peak about 1.1 GB with a 1 GB workspace; run peak 595 MB device memory |
| Model-only ceiling FPS per runner | Met | table below |
| Per-runner VRAM | Met | `vram_peak_mb` and `torch_peak_mb` in the results files |

## Measured (model only, srvgg_x4, batch 1, medians of 5 runs, 95% interval)
Source: `results/20261122T143703Z-model-only-srvgg_x4-p540-fp16.json`, `...-p540-fp32.json`, `...-p720-fp16.json`, `...-p1080-fp16.json`, `...-fp16-b2.json`, `...-fp16-b4.json`.

| Runner | p540 FP16 FPS | p540 FP32 FPS | p720 FP16 | p1080 FP16 (1 run) |
| --- | --- | --- | --- | --- |
| PyTorch | 4.8 (4.5-4.9) | 2.8 (1.9-2.8) | 2.7 | 1.2 |
| ONNX Runtime CUDA, IO binding | 4.8 (4.7-4.9) | 2.8 (1.3-2.8) | not measured | not measured |
| ONNX Runtime TensorRT EP | 8.8 (8.7-8.9) | not measured | not measured | not measured |
| TensorRT | 11.7 (11.6-11.8) | 3.4 (3.4-3.5) | 6.5 | 2.8 |

VRAM limits (device peak, includes other applications' memory): p720 TensorRT 2928 MB, p1080 (8K output) TensorRT 3130 MB: both inside the 3.2 GB budget. Batch 2 and 4 at p540 reach 12.6 fps (vs 11.7) with about 2 GB more memory.

## Decisions
ADR 0005 (engine cache key), 0009 (CUDA 12/13 and TensorRT 10/11 side by side), 0010 (precision from network types).

## What failed on the way
- ORT's CUDA provider silently fell back to CPU until the CUDA 13 libraries were installed; its TensorRT EP needed TensorRT 10 in an isolated directory.
- TensorRT 11 has no FP16/INT8 flags; FP16 needed an FP16 ONNX export.
- ORT's default INT32 bias quantisation is rejected by TensorRT 11.
- The first runs of FP32 ORT/PyTorch and of the INT8 engines were slower than the rest (memory pressure right after a large allocation or engine build in the same process); medians and intervals show it.
