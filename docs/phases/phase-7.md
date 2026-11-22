# Phase 7: Hardening and release: complete (version 0.1.0)

## Done
- README: generated results first (highlights, matrix, model-only, experiments, charts), then quick start, the five variants, how to reproduce, limits and non-goals, documentation map.
- `ARCHITECTURE.md`: data flow, variant table, modules, ownership, threading and streams, cancellation and resume, process-level runtime layout.
- Explain notes (`docs/explain/`): decode and zero-copy hand-off, colour conversion, runners and IO binding, the executor, pools and back-pressure, timing GPU work, statistics and benchmark hygiene, INT8 quantisation; each with "what breaks if done the obvious way" and five study questions.
- `CHANGELOG.md`, `CONTRIBUTING.md`, version 0.1.0, tag `v0.1.0`.
- `docs/blog-post.md` (draft, about 1,400 words) and `docs/resume.md` (three bullets, each number with its file and field).

## Acceptance
| Criterion | Result | Evidence |
| --- | --- | --- |
| A fresh clone plus the quick-start commands reproduces the results table on this machine | Met for the table: a fresh `git clone` regenerates the README results block identically with `vidpipe report` ("already up to date", no diff). Re-running the benchmarks from a fresh clone is the same committed script (`scripts/run_benchmarks.sh`, about 3 hours) and was not repeated a second time | command output, this phase |
| CI configuration present; CPU suite passes locally the way CI runs it | Met: `.github/workflows/ci.yml` steps run in a CPU-only environment built exactly as the workflow builds it (`artifacts/ci-venv`: CPU PyTorch, CPU ONNX Runtime, no GPU packages), inside a fresh clone: ruff, ruff format, mypy clean; `pytest -m "not gpu"` 382 passed, 0 failed | command output, this phase |
| Coverage of non-GPU code at or above 80%; type check clean | Met: 83.8% (`.coveragerc-cpu` omits only the six modules that cannot execute without a GPU; CI enforces `--cov-fail-under=80`); strict mypy clean on 63 source files | CI step |

## Found by the release checks (fixed)
- Two tests and one code path depended on this machine: `build_pipeline` reported "CUDA not available" before "input not found"; the `assets verify` test relied on generated clips that CI does not have; another test depended on the charger being connected.
- The INT8 quantiser called a helper that exists only in the GPU build of ONNX Runtime.

## Not done
- The full default benchmark matrix (5 runs x 660 frames per configuration); the reduced matrix was run twice instead.
- Pushing to GitHub: the repository owner's step (`git remote add origin <url>`, `git push -u origin main --tags`).
