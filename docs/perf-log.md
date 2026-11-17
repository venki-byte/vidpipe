# Performance log

Every performance change is one experiment: hypothesis, change, before and after from the benchmark harness, decision. Negative and neutral results stay in this log. Numbers are copied only from files in `results/`, with the file named. **No experiment has been run yet.**

## Entry template

```
### NN. Title
- Hypothesis:
- Change (one thing only):
- Measured before: results/<file>.json, config, median FPS (95% CI), CV
- Measured after:  results/<file>.json, same fields
- Throttled runs: yes/no
- Decision: keep / revert / inconclusive, and why
```

## Planned experiments (PLAN.md Phase 6)

| # | Experiment | Prerequisites | Status |
| --- | --- | --- | --- |
| 1 | float32 pageable upload vs uint8 pinned upload (A to B) | PyAV, clips | not run |
| 2 | ONNX Runtime through NumPy vs IO binding | onnxruntime-gpu | not run |
| 3 | ORT CUDA vs ORT TensorRT provider vs native TensorRT | ORT, TensorRT | not run |
| 4 | FP32 vs FP16, with quality | PyAV, clips | not run |
| 5 | Torch-op colour conversion vs fused kernel | CuPy | not run |
| 6 | Sequential vs overlapped; pool sizes; queue depths; event vs synchronise hand-off | NVDEC/NVENC for the full variants; CPU variants can test the executor | not run |
| 7 | Batch size 1, 2, 4 within the VRAM budget | runners | not run |
| 8 | INT8 Q/DQ with a calibration set, sensitivity scan, mixed precision | TensorRT | not run |
| 9 | Encoder preset vs end-to-end FPS | PyAV, clips | not run |
| 10 | Seek to the key frame instead of decode-and-discard for chunks | PyAV | not run |
| 11 | Anything the traces suggest | traces | not run |

Open hypotheses recorded while writing the code (untested): a synchronise at every hand-off costs overlap that CUDA events would recover (ADR 0002); the pool size rule `1 + depth + held` is the smallest size that avoids producer stalls (ADR 0004).

## Roofline note (required by Phase 6)

Not written: it needs measured kernel timings and memory traffic for the model and the colour kernel.
