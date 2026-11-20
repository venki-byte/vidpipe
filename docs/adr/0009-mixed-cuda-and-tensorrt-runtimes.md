# ADR 0009: CUDA 12 and 13, TensorRT 10 and 11 in one process

Status: accepted (Phase 2), forced by the published wheels.

## Context
No single set of public wheels matches everywhere on Windows:

| Component | Built for |
| --- | --- |
| torch 2.14.1+cu126 (newest build offered with a CUDA 12 index) | CUDA 12.6, cuDNN 9 |
| onnxruntime-gpu 1.32.0 | CUDA 13, cuDNN 9 |
| ORT's TensorRT execution provider | TensorRT 10 |
| tensorrt-cu12 11.5 (native runner) | TensorRT 11, CUDA 12 |
| PyNvVideoCodec 2.2.4 | ships its own `cudart64_12.dll` |

The driver (592.00, CUDA 13.1 level) runs all of them.

## Decision
Load each family side by side; their DLL names differ by major version (`cublas64_12` vs `cublasLt64_13`, `nvinfer_10` vs `nvinfer_11`):

1. CUDA 13 libraries for ORT come from `onnxruntime-gpu[cuda,cudnn]`; `onnxruntime.preload_dlls()` loads them.
2. TensorRT 10 for ORT's TensorRT EP lives in `artifacts/trt10` (installed with `pip --target` from NVIDIA's public index) and is preloaded by `OrtRunner(provider="tensorrt")`, including the per-architecture builder resource library.
3. torch is imported before PyNvVideoCodec, always.
4. Every runner asserts its active provider or engine, so a missing library is an error, never a silent CPU fallback.

## Alternatives
- **Pin an older ORT built for CUDA 12.** Possible, but it would fix the project to an old ORT for one benchmark arm, and its TensorRT EP would still target a different TensorRT than the native runner.
- **torch for CUDA 13.** Not offered on the PyTorch index used here at the time.
- **Separate processes per runtime.** Defeats zero-copy (ADR 0001).

## Consequences
- More DLLs in one process; ordering rules are documented in `docs/blockers.md` and enforced in code and `tests/conftest.py`.
- `pip install` alone does not reproduce the ORT-TensorRT arm; the extra command is in `docs/versions.md`.
