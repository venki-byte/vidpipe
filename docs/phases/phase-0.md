# Phase 0: Environment and scaffold: NOT complete

## Built
- Machine probed (see `docs/versions.md`): RTX 3050 Ti Laptop 4096 MiB, driver 592.00, Windows 11, Python 3.12.5, no FFmpeg, on mains.
- `.venv` with torch 2.14.1+cu126 (verified: CUDA available, device seen), numpy, pydantic, typer, pytest, ruff, mypy, pyyaml.
- Scaffold: `pyproject.toml`, `.gitignore`, MIT licence, pre-commit config (with a 1 MB file guard), CI workflow, `CONTRIBUTING.md`, `CHANGELOG.md`, README stub with generated-results markers.
- `vidpipe doctor` framework and 17 checks. Eleven pass or warn meaningfully on this machine today; four required checks (ORT session, TensorRT engine, NVDEC frame, NVENC frame) fail on purpose with "not implemented yet: needs <library> installed so its API can be verified".
- CLI: `doctor`, `assets make|fetch|verify`, `export`, `run`, `bench`, `report`, `trace`.

## Decisions
ADR 0001-0007 (see `docs/adr/`). Notably, GPU libraries are imported lazily so the CPU suite runs on a machine with no GPU, and the real `torch` is used by CPU tests too.

## Measured
Nothing performance-related. The doctor output on this machine is a command output, not a result.

## What failed
The first download of the GPU packages (about 2.5 GB of torch plus TensorRT libraries) did not complete on a slow connection. Seven parallel code-writing agents stopped early (usage limit and stalls) and saved nothing; the code was then written directly.

## What is left (acceptance criteria not yet met)
- Install onnxruntime-gpu, tensorrt-cu12, PyNvVideoCodec, cupy-cuda12x, av, opencv, nvidia-ml-py, matplotlib.
- Verify each API against the installed version and record it in `docs/versions.md`; write the four functional doctor checks; resolve ORT/torch CUDA and cuDNN compatibility.
- Lock file from `pip freeze`.
See `pending.md`.
