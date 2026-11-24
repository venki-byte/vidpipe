# STATUS

Last updated: 2026-11-22. Version 0.1.0, tagged `v0.1.0`.

## State: all phases 0-7 complete

| Phase | State | Record |
| --- | --- | --- |
| 0 Environment and scaffold | Complete; `vidpipe doctor` OK (only the optional FFmpeg binary is absent) | [phase-0](phases/phase-0.md) |
| 1 Assets, CPU baseline, correctness tools | Complete | [phase-1](phases/phase-1.md) |
| 2 Models and runners | Complete | [phase-2](phases/phase-2.md) |
| 3 GPU decode, colour, encode | Complete; identity suite 20/20 | [phase-3](phases/phase-3.md) |
| 4 Executor, failure handling | Complete; E = D byte-identical, stress 50x, hard-kill resume | [phase-4](phases/phase-4.md) |
| 5 Observability and harness | Complete; reproducibility 15/20 within CV (explained) | [phase-5](phases/phase-5.md) |
| 6 Optimisation study | Complete; 11 experiments, roofline note | [phase-6](phases/phase-6.md) |
| 7 Hardening and release | Complete | [phase-7](phases/phase-7.md) |

Tests: 496 passed in the full suite on this machine (unit, stress, GPU; final commit); CPU suite passes in a CPU-only environment as CI runs it, with 83.8% coverage of non-GPU code.

## Next steps (optional, phase 8 stretch and follow-ups)
Optional follow-ups: run the full default matrix, make the fused colour kernel the default for C-E,
use CUDA events for the stream hand-off, and the stretch items from the plan (C++ queue and pool,
Triton export, Linux/WSL check, NVENC 10-bit output).
