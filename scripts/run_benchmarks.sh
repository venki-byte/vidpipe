#!/usr/bin/env bash
# Reproduces every results file in results/ (run on mains power, from the repo root).
# Each command writes one JSON into results/; `vidpipe report` regenerates the README block.
set -u
V=".venv/Scripts/vidpipe.exe"; [ -x "$V" ] || V="vidpipe"
step() { echo "=== $(date -u +%H:%M:%S) $*"; "$@" || echo "!!! step failed: $*"; }

# Benchmarks are only meaningful on mains power: wait for the charger instead of failing.
PY=".venv/Scripts/python.exe"; [ -x "$PY" ] || PY="python"
until "$PY" -c "from vidpipe.obs.power import on_mains_power as m; raise SystemExit(0 if m() else 1)"; do
  echo "=== $(date -u +%H:%M:%S) waiting for mains power (plug in the charger)"; sleep 30
done

# Phase 5: matrix, twice (reproducibility: medians must agree within the measured CV)
step $V bench --matrix quick
step $V bench --matrix quick

# Phase 2 / 6: model-only ceilings, ORT NumPy vs IO binding, ORT CUDA vs ORT-TRT vs TRT, INT8
step $V bench-model --preset p540 --precision fp16 --runners torch,ort,ort_numpy,ort_trt,trt,trt_int8,trt_mixed --runs 5 --iters 100
step $V bench-model --preset p540 --precision fp32 --runners torch,ort,trt --runs 5 --iters 50
step $V bench-model --preset p540 --precision fp16 --runners trt --runs 5 --iters 50 --batch 2
step $V bench-model --preset p540 --precision fp16 --runners trt --runs 5 --iters 50 --batch 4
# VRAM limits: p720 secondary, p1080 stretch (attempted once; failures are recorded, not hidden)
step $V bench-model --preset p720 --precision fp16 --runners torch,trt --runs 3 --iters 30
step $V bench-model --preset p1080 --precision fp16 --runners torch,trt --runs 1 --iters 10

# Phase 6 pipeline experiments (one change each)
step $V bench --matrix exp-upload
step $V bench --matrix exp-color
step $V bench --matrix exp-overlap
step $V bench --matrix exp-preset
step env VIDPIPE_SYNC_MODE=spin $V bench --matrix exp-sync
step env VIDPIPE_SYNC_MODE=blocking $V bench --matrix exp-sync

# Roofline: measured bandwidth and math ceilings, colour kernels, model intensity
step .venv/Scripts/python.exe scripts/roofline.py

echo "=== done $(date -u +%H:%M:%S)"
