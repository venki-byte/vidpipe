# The statistics and benchmark hygiene (`vidpipe.bench`)

## How it works
- **Per run.** FPS, p50 and p95 frame time come from frame completion timestamps, with the warm-up frames discarded. Stage times come from cumulative snapshots taken at every completion, so they cover exactly the same frames as the FPS figure (no warm-up, no end-of-stream encoder flush).
- **Across runs.** Median, coefficient of variation, and a bootstrap 95% confidence interval for the median (10,000 resamples, seeded). Configurations are interleaved (A, B, C, A, B, C, ...).
- **Isolation.** Every run executes in a fresh worker process (`python -m vidpipe bench-worker`), so no run inherits another's allocations, arenas or autotuned kernels, and the harness process holds no GPU memory.
- **Hygiene checks recorded per run.** GPU utilisation and VRAM in use before the run (after waiting for an idle GPU), the VRAM baseline and the memory the run added, throttle-reason bits, the longest gap between frames, and the CUDA synchronisation mode. The machine is kept awake for the whole benchmark.
- **Flags.** `throttled`: a power-cap or thermal-slowdown bit was set. `contended`: the GPU was busy with other applications before the run, device memory reached 95% of the card, or two frames were more than 5 s apart (the machine slept). Contended runs are excluded from a configuration's statistics when it has clean runs, and the report shows how many were excluded.

## Why it is built this way
A laptop GPU drifts with temperature and power, and is shared with the desktop. Every rule above answers something observed on this machine:
- Without isolation, runs that followed a heavy configuration started with gigabytes of VRAM in use and some ran at half speed.
- With a browser actively drawing on the same GPU, runs slowed 2 to 3 times; with the browser merely holding 2 GB but idle, speed was unchanged. Hence "contended" means activity or memory pressure, not memory held.
- A run that spanned an overnight sleep produced a meaningless measurement; the keep-awake request and the frame-gap check prevent and detect it.
- Stage totals that included warm-up and the encoder flush disagreed with the frame time by up to 13%; measuring over the same window brought every sequential configuration within about 3%.

## What breaks if done the obvious way
- Reporting the best of N runs: it is the luckiest run, not the typical one.
- Running all of A then all of B: B inherits a hot GPU and looks slower for a reason unrelated to the code.
- A confidence interval from the normal formula with 3 to 5 runs: it assumes a shape nobody checked.
- Averaging in a failed, stalled or contended run: one bad run moves the mean and hides behind the median only if there are enough clean runs; flagging makes it visible either way.
- Reading device-wide VRAM as "this run's memory": it includes every other process. The baseline makes the run's own share visible.

## Interview questions
1. **Why the median and a bootstrap interval?** The median resists one outlier; the bootstrap makes no assumption about the distribution of a handful of runs.
2. **How do you know two benchmark invocations agree?** Their medians differ by less than the larger coefficient of variation of the two; Phase 5 checks this for every configuration of the matrix.
3. **Why a fresh process per run?** So each run starts from the same state and its memory figure is its own; start-up happens before the measured window, so it costs wall time, not accuracy.
4. **What makes a run "contended", and why not just "other apps hold VRAM"?** Activity before the run or real memory pressure. Held-but-idle memory was measured to have no effect, so penalising it would throw away good runs.
5. **Why must stage times and FPS use the same frames?** Otherwise the stage breakdown does not add up to the frame time and the "where does the time go" answer is wrong; here the remaining gap (about 2-3%) is executor bookkeeping between stages.
