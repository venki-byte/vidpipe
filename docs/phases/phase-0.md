# Phase 0: Environment and scaffold: complete

## Built
- Machine probed and recorded (`docs/versions.md`): RTX 3050 Ti Laptop, 4096 MiB, driver 592.00, Windows 11, Python 3.12.5, no FFmpeg binary.
- `.venv` with every package installed and verified against its installed version; exact pins in `requirements.lock` (it carries the PyTorch CUDA index).
- Scaffold: `pyproject.toml` (0.1.0, SPDX licence), MIT licence, `.gitignore`, pre-commit (ruff, mypy, a 1 MB file guard), CI workflow (lint, type check, CPU tests with 80% coverage of non-GPU code), `CONTRIBUTING.md`, `CHANGELOG.md`.
- `vidpipe doctor`: 17 checks that test rather than assume, including an ONNX Runtime session with its active provider asserted, a TensorRT engine build and run, one NVDEC frame and one NVENC frame.

## Acceptance
| Criterion | Result |
| --- | --- |
| `vidpipe doctor` passes, or failing rows have a documented fallback | Met: 16 required checks pass; the only failure is the optional FFmpeg binary, whose fallback (PyAV bundles FFmpeg) is printed in the row |
| `pytest -m "not gpu"` passes; first commits in place | Met, in the development environment and in a CPU-only environment built exactly as `ci.yml` builds it (`artifacts/ci-venv`, CPU PyTorch, no GPU packages) |

## The hard part: CUDA versions
ONNX Runtime 1.32 is built for CUDA 13; PyTorch here is the CUDA 12.6 build. The CUDA provider silently fell back to the CPU until the CUDA 13 runtime was installed as pip packages (`onnxruntime-gpu[cuda,cudnn]`) and preloaded. Both CUDA majors now live in one process (ADR 0009, `docs/blockers.md` item 1).

## What failed on the way
- The first package download did not complete on a slow connection; parallel code-writing agents stopped early and saved nothing; the code was written directly afterwards.
- A PyAV check written from memory used an attribute that does not exist in PyAV 19 (`av.filters_available`); `vidpipe doctor` caught it and it was fixed (`av.filter.filters_available`).
