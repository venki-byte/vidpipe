# Phase 4: Executor, queues, pools, overlap, failure handling: complete

## Built
- `Stage` interface (`setup`, `process`, `flush`, `teardown`), `BoundedQueue` with close and abort, `BufferPool` with wait-time metrics.
- One `Executor` with sequential and overlapped modes. Overlapped: a thread per stage, a bounded queue between stages, a CUDA stream per GPU stage, and a stream synchronise at every hand-off. The executor releases consumed pool buffers after that synchronise.
- Back-pressure, cancellation (Ctrl-C finishes in-flight frames and finalises a playable file), exception propagation (first error aborts all queues and pools, every stage is torn down on its own thread, the caller gets the original traceback).
- Chunked processing at key frames with an atomic JSON checkpoint (`run --chunk-frames N`), concatenation without re-encoding that keeps absolute timestamps.
- Cumulative stage-time snapshots at every completion, so stage times can be computed over exactly the measured frames (Phase 5).

## Acceptance: met
| Criterion | Evidence |
| --- | --- |
| Variant E output identical to variant D | Byte-identical files (same SHA-256): `tests/gpu/test_variants.py::test_overlapped_variant_e_equals_sequential_variant_d`. Overlapped tensors equal sequential bit for bit: `tests/gpu/test_gpu.py::test_overlapped_with_cuda_streams_is_bit_exact_with_sequential` |
| Stress tests pass 50 consecutive runs | `tests/stress/test_stress.py`: random per-stage delays with a pool of one, a stage raising on frame N, and a stalled sink, 50 repetitions each (`STRESS_REPEATS`, default 50); no deadlock, no leaked buffer, no leaked thread |
| Resume: kill mid-run, restart, final file passes the identity checks | `tests/gpu/test_resume.py`: 1080p job hard-killed (`Process.kill`) after at least two of ten chunks, restart redoes only the rest, final file has all 600 frames, identical increasing timestamps and luma PSNR above the identity threshold |

## Bugs found by these tests (fixed)
- `concat_chunks` shifted chunks that already carried absolute timestamps, doubling time after the first chunk. It now shifts a chunk only if it would overlap what came before, using the first *pts* (the first dts can be negative with B-frames).
- A stage releasing its own input buffer would let the producer overwrite data still read by queued GPU work; ownership moved to the executor.

## Decisions
ADR 0002 (threads and a stream per stage), 0003 (bounded queues), 0004 (pools and sizing).

## Left
The event-based stream hand-off (instead of a host synchronise) is the obvious next optimisation; the overlap experiment in `docs/perf-log.md` measures what the current rule leaves on the table.
