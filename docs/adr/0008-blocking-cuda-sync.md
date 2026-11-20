# ADR 0008: Blocking CUDA synchronisation by default in the CLI

Status: accepted (Phase 3), measured in experiment 10 of `docs/perf-log.md`.

## Context
The sequential pipelines wait for the GPU after every stage (`SyncClock`, stream hand-off, NVENC input). By default CUDA *spin-waits*: the waiting thread polls and keeps one CPU core at 100% while the GPU does the work. The identity acceptance suite requires that no CPU core is saturated, and a saturated core also steals CPU time from the threads that demux, mux and run Python in the overlapped variant.

A microbenchmark (synchronised 2048x2048 matmul loop) on this machine measured cpu/wall = 1.00 with the default and 0.04 with blocking synchronisation, at about 4% more wall time.

## Decision
`vidpipe run`, `bench`, `bench-model`, `trace` and `int8` call `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` on the torch-bundled CUDA runtime before the first CUDA call (`vidpipe.cuda_setup`). `VIDPIPE_SYNC_MODE=spin` restores the default. The mode actually applied is written into every result's `notes.sync_mode`, so the two are never mixed silently.

## Alternatives
- **Leave spin-wait.** Lowest wake-up latency, one core lost per waiting thread. Kept available for the experiment.
- **`cudaDeviceScheduleYield`.** Yields the time slice but still busy-loops; does not free the core under load.
- **Fewer synchronisations.** The real long-term fix (events instead of host waits, ADR 0002); orthogonal and still worth doing.

## Consequences
- The flag must be set before the CUDA context exists. Library users who import torch and touch CUDA first get a logged warning and spin-wait.
- Wake-up latency after each wait is higher; experiment 10 measures what that costs end to end.
