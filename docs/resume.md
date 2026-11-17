# Resume bullets: template (no numbers yet)

Rule (CLAUDE.md): a bullet may only use a number that appears in a results file. Each bullet below lists the file and field every number must come from. **Nothing has been measured, so there are no bullets yet.** Fill a bullet only after its source exists, and keep the "Source" line next to it.

## Candidate 1: pipeline speed-up
> Built a GPU-resident video inference pipeline (NVDEC, TensorRT FP16, NVENC) that processes `[X]` fps vs `[Y]` fps for a CPU-I/O baseline (`[Z]`x) on a 4 GB laptop GPU, with a reproducible benchmark.

Source: `results/<file>.json`, `runs[].fps` medians for pipelines A and E (same model, preset, clip), 95% bootstrap interval from `vidpipe report`.

## Candidate 2: finding where the time goes
> Instrumented a multi-stage pipeline with CUDA-event-correct timing and Chrome traces; showed `[stage]` accounted for `[P]%` of frame time and removed `[Q]` ms per frame with `[change]`.

Source: `runs[].stage_ms.<stage>` before and after, entries in `docs/perf-log.md`.

## Candidate 3: correctness and reliability
> Proved every GPU path against a CPU reference (colour conversion, model, full pipeline) and stress-tested back-pressure, error propagation and crash-resume with `[N]` consecutive clean runs.

Source: the test suite (`pytest`), stress repetitions (`STRESS_REPEATS`, default 50), and `quality.psnr_vs_reference_db` in the results file for the pipeline comparison. The 50-repetition stress result is already true and verified (see `tests/stress`); the other figures are not measured.

## Not to claim
Anything about image quality of the super-resolution model beyond "matches the reference" (the model is a fixed input; seeded random weights are used until the public weights are pinned); any number from a run flagged `throttled`.
