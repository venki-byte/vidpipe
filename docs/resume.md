# Resume bullets (every number from a results file)

Rule (CLAUDE.md): a bullet uses only numbers that appear in a results file; each source is listed under the bullet. All files were produced by `scripts/run_benchmarks.sh` from commit `39924a4`.

## 1. End-to-end speed-up without changing the model
> Built a GPU-resident video inference pipeline (NVDEC, CUDA colour kernels, TensorRT FP16, NVENC) that raised a 4x super-resolution job from 0.84 to 11.3 fps (13.5x) and a 1080p identity pipeline from 2.7 to 373.5 fps on a 4 GB laptop GPU, with frames never leaving GPU memory.

Sources: `results/20261122T152334Z-exp-upload.json` -> variant A srvgg_x4 p540, median `fps` 0.84; `results/20261122T153207Z-exp-color.json` -> `experiments/D_kernel`, median `fps` 11.31 (srvgg_x4) and 373.5 (identity p1080); `results/20261122T134807Z-quick.json` -> variant A identity p1080, median `fps` 2.7. Ratios as printed by the generated README highlights.

## 2. Profiling and the roofline
> Measured where each frame's time goes and placed every stage on a measured roofline: found nearly three-quarters of the baseline frame in CPU colour conversion, wrote fused CUDA kernels that cut conversion from 3.6 to 0.3 ms per 1080p frame (memory-bound, 76-99 GB/s), and showed the TensorRT engine at 99.5% of the GPU's measured FP16 throughput.

Sources: `results/20261122T152334Z-exp-upload.json` -> variant A `stage_ms.to_nv12` 784.8 and `stage_ms.to_rgb` 68.0 of a 1190 ms frame (1/`fps`); `results/20261122T153207Z-exp-color.json` -> D vs D_kernel `stage_ms.to_rgb` 3.56 -> 0.28; `results/roofline/20261122T155909Z-roofline.json` -> `colour_1080p.fused_kernel.to_rgb_gbs` 76.0, `to_nv12_gbs` 99.3, `model_p540_fp16.achieved_tflops` 14.51 vs `measured_ceilings.fp16_matmul_tflops` 14.59.

## 3. Measurement rigour and reliability
> Wrote a benchmark harness that isolates every run, waits for an idle GPU, keeps the machine awake, flags throttled or contended runs and reports medians with bootstrap intervals; proved every GPU path against a CPU reference and survived 50-run stress tests and hard-kill resume.

Sources: harness behaviour in `src/vidpipe/bench/`; stress repetitions `STRESS_REPEATS=50` in `tests/stress/test_stress.py`; hard kill in `tests/gpu/test_resume.py`; variant E byte-identical to D in `tests/gpu/test_variants.py`. No performance number is claimed in this bullet.

## Not to claim
- Any super-resolution *image quality* beyond "matches the FP32 reference" (53.5 dB for TensorRT FP16).
- INT8 as an improvement: it was slower and lower quality (`docs/perf-log.md`, experiment 8).
- Differences under about 5% between results files from different sessions.
