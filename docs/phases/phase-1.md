# Phase 1: Assets, CPU baseline, correctness tools: code written, acceptance NOT met

## Built and tested (CPU, no PyAV needed)
- `vidpipe.quality`: PSNR, SSIM (Gaussian window, validated on closed-form cases), frame count and timestamp checks.
- `vidpipe.color`: spec, NumPy reference (NV12/P010, both matrices, both ranges) against a hand-checkable colour table; Torch-op version tested against the reference on CPU and on the GPU.
- Results schema v1 with a version check, plus the README generator.
- Variant A and B stages run through the real executor with fake decoder/encoder: frames in equal frames out, pts preserved, pixels within 2 codes for block-constant chroma.

## Written but never executed (PyAV not installed)
`io/decode.py`, `io/encode.py`, `io/mux.py`, `assets.py` (clip generation and the manifest merge are tested only for their pure parts). `vidpipe assets make` has never run.

## Acceptance criteria
- Variant A with `identity` on `p1080`: frame count, timestamps, PSNR threshold: NOT MET (needs PyAV and the clips).
- Variant A with `srvgg_x4` on `p540` within the VRAM budget: NOT MET (same reason).

## Notes
- `srvgg_x4` currently falls back to seeded random weights because the manifest hash is not pinned. Every result will carry that fallback note.
- FP16 vs FP32 PSNR on seeded random weights printed about 74.9 dB in a small test. That says nothing about the real model and is not a result.
