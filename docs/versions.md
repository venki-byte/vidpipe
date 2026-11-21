# Versions

What this machine is, and the library versions the code was verified against. Every API used
in `src/` was checked against these installed versions (docstrings, `inspect.signature`, the
package's own source, and running it), not written from memory. Exact pins: `requirements.lock`.

## Machine (probed 2026-11-17)

| Item | Value | How it was read |
| --- | --- | --- |
| OS | Microsoft Windows 11 Home Single Language, 10.0.26200 | `Get-CimInstance Win32_OperatingSystem` |
| CPU | 11th Gen Intel Core i7-11800H, 8 cores / 16 threads | `Get-CimInstance Win32_Processor` |
| RAM | 15.7 GB | `Win32_ComputerSystem.TotalPhysicalMemory` |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU (Ampere, sm_86) | `nvidia-smi`, `torch.cuda.get_device_capability()` |
| VRAM | 4096 MiB (planning budget 3.2 GB) | `nvidia-smi --query-gpu=memory.total` |
| Driver | 592.00 (CUDA 13.1 level); PyNvVideoCodec minimum on Windows is 531.61 | `nvidia-smi` |
| NVENC / NVDEC | HEVC and H.264 encode (min 129x33 HEVC, 145x49 H.264); 10-bit encode supported | `PyNvVideoCodec.GetEncoderCaps` |
| Python | 3.12.5 | `py -3.12 --version` |
| FFmpeg binary | not installed (PyAV bundles the FFmpeg libraries it needs) | `Get-Command ffmpeg` |

## Libraries (verified)

| Library | Version | Notes from verification |
| --- | --- | --- |
| torch | 2.14.1+cu126 | From `https://download.pytorch.org/whl/cu126`. CUDA 12.6, cuDNN 9.10.2. `torch.onnx.export` signature checked (`dynamo`, `dynamic_axes`). |
| onnxruntime-gpu | 1.32.0 | Built for CUDA 13. Needs `pip install "onnxruntime-gpu[cuda,cudnn]==1.32.0"` and `onnxruntime.preload_dlls()` next to torch cu126. IO binding, `quantize_static` (Q/DQ, `calibration_cache_path`, `QuantizeBias`) checked. |
| TensorRT (native runner) | tensorrt-cu12 11.5.0.63 | No FP16/INT8 builder flags; `STRONGLY_TYPED` networks, `set_tensor_address`, `execute_async_v3`, `EngineInspector`, `MemoryPoolType.WORKSPACE`. |
| TensorRT (ORT's TensorRT EP) | tensorrt-cu12-libs 10.16.1.11 | Isolated in `artifacts/trt10`: `pip install --no-deps --target artifacts/trt10 --index-url https://pypi.nvidia.com tensorrt-cu12-libs==10.16.1.11` (public, no login). |
| PyNvVideoCodec | 2.2.4 | Demuxer iteration, `Decode`/drain with empty `PacketData`, CAI plane views with strides, `CreateEncoder(width, height, "NV12", False, codec=, bf=, gop=, colorspace=)`, `Encode` takes an object whose `cuda()` returns planes; must be imported after torch. |
| cupy-cuda12x | 14.2.0 | `RawKernel` compiles with NVRTC; `Stream.from_external(torch_stream)`; zero-copy `cp.asarray(tensor)`. |
| av (PyAV) | 19.0.2 | Filter graph sources (`av.filter.filters_available`), encoders libx264/libx265, plane `line_size`, `add_stream_from_template`. |
| onnx / onnxscript | 1.23.2 / 0.7.2 | Export and graph inspection. |
| nvidia-ml-py | 13.615.71 | Installed; telemetry uses `nvidia-smi` (verified field names), the NVML backend is optional. |
| numpy, pydantic, typer, matplotlib, psutil | see `requirements.lock` | |
| Dev tools | pytest 9.2.0, ruff, mypy 2.4.1 | |

## Process-level layout

CUDA 12 (torch, TensorRT 11) and CUDA 13 (ONNX Runtime) libraries, and TensorRT 10 (ORT's TensorRT EP) and 11 (native runner), share one process. Their DLL names differ by major version. Rules: import torch before PyNvVideoCodec; call `onnxruntime.preload_dlls()` before creating ORT sessions; preload TensorRT 10 (including `nvinfer_builder_resource_sm86_10.dll`) before an ORT TensorRT session. See ADR 0009 and `docs/blockers.md`.

## Reproducing the environment

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.lock
pip install -e . --no-deps
# optional, only for ORT's TensorRT EP experiment:
pip install --no-deps --target artifacts/trt10 --index-url https://pypi.nvidia.com tensorrt-cu12-libs==10.16.1.11
```
