# Versions

What this machine is, and which library versions the code was verified against.
Only values that were actually observed are recorded. "Not verified" means the library was not
installed when the code was written, so no code has been written against its API yet.

## Machine (probed 2026-11-17)

| Item | Value | How it was read |
| --- | --- | --- |
| OS | Microsoft Windows 11 Home Single Language, 10.0.26200 | `Get-CimInstance Win32_OperatingSystem` |
| CPU | 11th Gen Intel Core i7-11800H, 8 cores / 16 threads | `Get-CimInstance Win32_Processor` |
| RAM | 15.7 GB | `Win32_ComputerSystem.TotalPhysicalMemory` |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU | `nvidia-smi --query-gpu=name` |
| VRAM | 4096 MiB | `nvidia-smi --query-gpu=memory.total` |
| Driver | 592.00 (minimum for PyNvVideoCodec on Windows per PLAN.md: 531.61) | `nvidia-smi` |
| Driver CUDA level | 13.1 | `nvidia-smi` header |
| Python | 3.12.5 | `py -3.12 --version` |
| git | 2.45.2.windows.1 | `git --version` |
| FFmpeg | not installed | `Get-Command ffmpeg` found nothing |
| Power | on mains (battery status 2, 100%) | `Win32_Battery` |

VRAM planning budget: 3.2 GB peak (CLAUDE.md).

## Libraries

| Library | Version | Status |
| --- | --- | --- |
| torch | 2.14.1+cu126 | Installed. `torch.cuda.is_available()` is True; reports CUDA 12.6, cuDNN 9.10.2 (`91002`); sees the GPU by name. |
| onnxruntime-gpu | 1.32.0 offered by pip | Not installed. Not verified. CUDA/cuDNN compatibility with torch cu126 still to be resolved. |
| tensorrt-cu12 | 11.4.0.106 offered by pip | Not installed (download did not complete). Not verified. |
| PyNvVideoCodec | 2.2.4 offered by pip | Not installed. Not verified. |
| cupy-cuda12x | 14.2.0 offered by pip | Not installed. Not verified. |
| av (PyAV) | — | Not installed. I/O code is written but has not been executed. |
| numpy, pydantic, typer, pyyaml, pytest, ruff, mypy | — | Install was in progress when this was written; see `pending.md`. |

## Notes

- PyTorch was installed from `https://download.pytorch.org/whl/cu126`. The `cu128` index
  offered up to 2.11.0 and `cu126` up to 2.14.1 at the time; `cu126` was chosen for the newer
  torch build.
- The lock file (`requirements.lock`) does not exist yet. It is written from `pip freeze` once
  every package is installed and `vidpipe doctor` passes.
