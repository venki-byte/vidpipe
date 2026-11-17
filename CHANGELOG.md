# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow semantic versioning.

## [Unreleased]

Work in progress towards 0.1.0. See [docs/STATUS.md](docs/STATUS.md) for the current phase.

### Added

- Repository scaffold: packaging, lint/type/test configuration, CI workflow, pre-commit hooks.
- CPU reference colour conversion (NV12/P010 to and from planar RGB) and quality metrics.
- Pipeline primitives: stage interface, bounded queue, buffer pool, executor.
- Results schema v1 and benchmark statistics.
- Config, pipeline variants A-E as YAML, benchmark matrix, harness, report and README generator.
- Torch runner, model definitions, weight handling, GPU colour conversion (Torch ops).
- Overlapped executor with CUDA streams, tracing, chunked resume logic, stress tests.
- Tracer, GPU-correct timers, NVML sampler, environment capture.
- CLI (`doctor`, `assets`, `export`, `run`, `bench`, `report`, `trace`) and doctor checks.
- CPU I/O, muxing and clip generation through PyAV (written, not yet executed).
