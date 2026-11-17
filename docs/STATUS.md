# STATUS

Last updated: 2026-11-17

## Where the work stands
Everything that needs no large download is written, tested and committed. 373 tests pass (4 skipped pending `av`/`onnx`), coverage 84%; `ruff` and strict `mypy` are clean. Stress scenarios pass 50 consecutive repetitions.

| Phase | State |
| --- | --- |
| 0 Environment and scaffold | Partial: torch works; ORT, TensorRT, PyNvVideoCodec, CuPy, PyAV not installed; 4 doctor checks fail on purpose |
| 1 Assets, CPU baseline | Code written; blocked on PyAV (clips cannot be generated) |
| 2 Models and runners | Models and TorchRunner done; ONNX export written but untested; ORT/TRT runners not started |
| 3 GPU decode / colour / encode | Torch-op colour done and GPU-tested; NVDEC/NVENC/fused kernel not started |
| 4 Executor | Done and stress-tested; resume end-to-end test needs real clips |
| 5 Observability and harness | Done and unit-tested; no real benchmark has run |
| 6 Optimisation study | Not started |
| 7 Release | Docs partly written |

## Next step
Follow [pending.md](../pending.md): install the packages on a fast connection, then verify and write the library-dependent parts.
