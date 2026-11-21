# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow semantic versioning.

## [0.1.0] - 2026-11-21

First complete version: all five pipeline variants run on the target laptop GPU, every GPU path
is checked against a CPU reference, and the benchmark results in `results/` were produced by
`scripts/run_benchmarks.sh` from a clean commit.

### Added
- Pipeline library: `Stage`, bounded queues with close/abort, buffer pools with wait metrics, one
  `Executor` with sequential and overlapped (thread and CUDA stream per stage) modes,
  cancellation to a playable partial file, exception propagation with the original traceback.
- I/O: PyAV CPU decode/encode with explicit pitch handling; NVDEC and NVENC through
  PyNvVideoCodec; packet muxing with original timestamps; chunked, resumable runs that
  concatenate without re-encoding.
- Colour conversion NV12/P010 <-> planar RGB: NumPy reference, PyTorch ops, fused CuPy kernels;
  BT.601/BT.709, limited/full range, 8/10-bit.
- Models: `SRVGGNetCompact` (public Real-ESRGAN weights pinned by SHA-256) and `Identity`; ONNX
  export with dynamic shapes; INT8 Q/DQ study with per-layer sensitivity and mixed precision.
- Runners: PyTorch, ONNX Runtime (CUDA or TensorRT EP, IO binding), TensorRT 11 with a keyed
  engine cache and per-layer reports.
- Five variants A-E as configuration, plus one-change experiment configurations.
- Benchmark: isolated worker per run, idle-GPU wait, keep-awake, throttle and contention flags,
  stage times over the measured window, VRAM baseline, bootstrap intervals, results schema v1,
  model-only benchmark, roofline measurement script.
- Reports: generated README results block and charts.
- `vidpipe doctor` with functional checks (ORT session, TensorRT engine, NVDEC and NVENC frames).
- Tests: CPU suite (CI) with 80% coverage of non-GPU code enforced; GPU suite including the
  identity acceptance suite, runner agreement, variant E = D byte-identical, hard-kill resume;
  stress tests at 50 repetitions.
- Documentation: architecture, ten ADRs, explain notes with study questions, phase records,
  performance log, blockers record, verified versions.

### Fixed during development (kept for the record)
- `concat_chunks` doubled timestamps of chunks that already carried absolute timestamps.
- Stage times included warm-up and encoder flush, so they did not add up to the frame time.
- Benchmark runs inherited GPU state from earlier runs in the same process.
- Device-wide VRAM was reported as a run's own memory.
