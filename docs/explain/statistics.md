# The statistics (`vidpipe.bench.stats`, harness)

## How it works
Each run yields FPS, p50 and p95 frame time from frame completion timestamps, with the warm-up frames discarded. Across runs of one configuration: median, coefficient of variation, and a bootstrap 95% confidence interval for the median (10,000 resamples, seeded). Runs of different configurations are interleaved (A, B, A, B, ...).

## Why it is built this way
A laptop GPU drifts with temperature and power, and a handful of runs is not normally distributed, so the bootstrap makes no distribution assumption and the median ignores a single throttled run. Interleaving spreads the drift across configurations instead of charging it to whichever ran last. A throttle flag from the GPU's own throttle-reason bits marks runs that were slowed.

## What breaks if done the obvious way
- Reporting the best of N runs: it is the luckiest run, not the typical one.
- Running all of A then all of B: B inherits a hot GPU and looks slower for a reason unrelated to the code.
- A confidence interval from the normal formula with 5 runs: it assumes a shape nobody checked.
- Averaging in a failed run: the harness records failures separately and never averages them.

## Interview questions
1. **Why the median?** It is robust to one outlier run.
2. **What does the CV tell you?** Run-to-run noise; two medians that differ by less than it are not distinguishable. The Phase 5 acceptance test uses this.
3. **How does a bootstrap CI work?** Resample the runs with replacement many times, take the median of each, and read the 2.5th and 97.5th percentiles.
4. **Why seed the bootstrap?** The same results file must always produce the same table.
5. **What does the throttle flag cover?** Any sample with a power-cap or thermal-slowdown bit set; idle and application-clock bits do not count.
