# Phase 5: Observability and the benchmark harness: complete (one criterion partly met, explained)

## Built
- `Tracer` (Chrome trace JSON: spans per stage per frame, queue-depth counters; opens in Perfetto), `SyncClock` and `CudaEventTimer`, `NvmlSampler` (utilisation, memory, power, temperature, NVDEC/NVENC utilisation, throttle-reason bits).
- Harness: interleaved schedule, warm-up discarded, every run in a fresh worker process, idle-GPU wait, keep-awake, per-run hygiene record (pre-run GPU state, VRAM baseline and added memory, longest frame gap, throttle reasons, sync mode), `throttled` and `contended` flags, failures recorded and never averaged.
- Statistics: per-run FPS, p50, p95 from completion times; stage times over the same measured frames; across runs median, CV and seeded bootstrap 95% interval.
- `vidpipe report`: README block (latest file of each kind), throughput and stage tables, charts.
- `scripts/run_benchmarks.sh`: the single committed command behind every results file.

## Acceptance
| Criterion | Result | Evidence |
| --- | --- | --- |
| `vidpipe bench` runs a full matrix unattended and writes results | Met | `results/20261122T122847Z-quick.json`, `results/20261122T134807Z-quick.json` (commit `39924a4`, 60 configurations x runs each; the first pass recorded one run lost to a system suspend as a failure). The full `default` matrix (40 configurations x 5 runs x 660 frames) was not run; see below. |
| Two invocations give medians within the measured CV | Partly met: 15 of 20 configurations | The other 5 moved 2.2-4.4% between passes while their within-pass CV was 0.9-3.5%. See "What the reproducibility check showed". |
| Stage times sum to within 5% of the frame time (sequential variants) | Met | Every sequential configuration is between -2.3% and -0.1% in both passes; the remainder is executor bookkeeping between stages that no stage owns. |

## What the reproducibility check showed
- Within one session most GPU configurations are very stable (first pass CV 0.2-3.7%; second pass the same except C identity H.264 at 26% and E identity H.264 at 12%, each from one slow run), so the "within CV" test is strict for them. Between two sessions about an hour apart, medians of the stable configurations moved up to 2.5% (D) and 4.4% (B srvgg_x4). Between-session drift (GPU temperature, power-limit state, CPU boost while the battery charged) is larger than within-session noise.
- Practical consequence, stated in the README: on this laptop, differences under about 5% between results files from different sessions are not meaningful; differences between configurations inside one file (interleaved runs) are.
- The CPU-bound variants (A, B identity) have a much larger spread (CV up to 48%): their slow runs coincide with the period right after the laptop was plugged in from a low battery, when CPU clocks were held back. The GPU idle check cannot see CPU power state; medians are robust to it.

## Bugs found while building the harness (all fixed before the final runs)
1. Stage totals included warm-up frames and the encoder's end-of-stream flush: gaps up to +12.8%. Fixed by snapshots at every completion.
2. Runs in one process inherited GPU state; a slow run started with 2.2 GB already in use. Fixed with a fresh worker per run.
3. Desktop applications using the GPU halved some runs. Measured that memory merely held by them does not matter but activity does; the harness now waits for an idle GPU and flags activity or memory pressure.
4. A run spanned an overnight sleep. The benchmark now keeps the machine awake and flags any frame gap over 5 s. (A lid close still suspends the laptop; that is a human step.)

## Not done
The full default matrix (about 13,000 frames per configuration-run pair, many hours dominated by variant A at about 2 fps) was not run; `vidpipe bench --matrix default` runs it unchanged.
