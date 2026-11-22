# Phase 1: Assets, CPU baseline, correctness tools: complete

## Built
- `vidpipe assets make`: 19 clips from FFmpeg's built-in sources through PyAV (testsrc2, smptehdbars, mandelbrot; p540, p720, p1080; H.264 and HEVC 8-bit; one HEVC 10-bit), BT.709 limited tags, key frame every 30 frames, each recorded in `assets/manifest.toml` with its parameters, the equivalent `ffmpeg` command and its SHA-256. `vidpipe assets verify` checks them (19/19).
- `vidpipe.quality`: PSNR, SSIM, frame-count and timestamp checks (unit-tested on known answers), video comparison.
- NumPy reference colour conversion, both directions, both matrices, both ranges, 8 and 10 bit, tested against a hand-checkable colour table.
- Variant A end to end; results schema v1 and the writer.

## Acceptance
| Criterion | Result | Evidence |
| --- | --- | --- |
| A, identity, p1080: frame count equal | Met | 600 in, 600 out (command output, `vidpipe run -p A -m identity`) |
| Timestamps identical | Met | all 600 identical and increasing (`compare_videos`) |
| PSNR above a measured, justified threshold | Met | luma PSNR 36.5 dB mean, 36.1 dB minimum. Justification below |
| A, srvgg_x4, p540 within the VRAM budget | Met | peak device memory 647 MB, of which the run added about 510 MB (`results/20261122T122847Z-quick.json`) |

## The PSNR threshold, measured and justified
- Re-encoding the decoded input directly (no pipeline) gives 42.7 dB mean, 40.7 dB minimum on the same frames: the codec's ceiling.
- The identity pipeline gives 36.5 dB, about 6 dB lower. The cause was found, not assumed: legal Y'CbCr values in the saturated `testsrc2` pattern lie outside the RGB cube, and the RGB clamp alone (no codec) costs about 38 dB of luma PSNR on that clip, against 52.5 dB on mandelbrot and 48.2 dB on colour bars.
- Threshold for testsrc2 identity runs: 36 dB; for colour bars: 46 dB (identity suite, Phase 3).

## Notes
- The public Real-ESRGAN weights were fetched, loaded with every key matching, and pinned by SHA-256; a stored-output-hash test guards them.
- Variant A is slow by design (float64 NumPy conversion of every frame); its numbers are the baseline, not a target.
