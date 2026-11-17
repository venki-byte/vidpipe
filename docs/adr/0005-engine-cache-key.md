# ADR 0005: TensorRT engine cache key

Status: accepted as a design; **not implemented** (TensorRT is not installed).

## Context
A TensorRT engine is specific to the GPU, the TensorRT version, the precision and the shape profile. Loading a stale engine fails or, worse, runs wrongly.

## Decision
Cache file name = hash of: SHA-256 of the ONNX model, GPU name, compute capability, TensorRT version, precision, and the optimisation profile (min/opt/max shapes), plus the builder memory limit. Engines live in `artifacts/engines/` (git-ignored). A cache miss rebuilds; a deserialisation failure deletes the file and rebuilds, and logs it.

## Alternatives
- **Key by model file name only.** Silently reuses engines after a driver or TensorRT upgrade.
- **Always rebuild.** Slow (minutes on this card) and makes benchmarks measure build time if not careful.

## Consequences
- Engine build time is reported separately from run time.
- Any change in the key components invalidates the cache automatically.
