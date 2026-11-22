# From 0.84 to 11.3 frames per second without touching the model

*Where the time goes in a GPU video pipeline on a 4 GB laptop, measured.*

## The result

A 4x super-resolution model (Real-ESRGAN's compact `realesr-general-x4v3`) upscaling 960x540 video to 3840x2160 ran at **0.84 frames per second** in a straightforward pipeline and at **11.3** in the fastest one I built, on the same laptop GPU and with the same model weights. For an identity model at 1080p, where the model does almost nothing and the pipeline is all that is left, the gap was **2.7 to 373.5 fps**. None of the speed-up came from changing the model.

Every number here comes from a JSON file produced by the benchmark harness from one commit of the repository; the file is named next to each figure.

## The setup

- **Hardware.** An RTX 3050 Ti Laptop GPU: 4 GB of memory, Ampere, hardware H.264/HEVC decode and encode. It runs hot: most GPU-heavy runs hit the card's power cap and often its thermal limit, and the results record it.
- **Job.** Decode a clip, convert YUV to RGB, run the model, convert back, encode HEVC, keep every timestamp.
- **Five variants**, each differing from the previous by one idea: (A) CPU decode, NumPy conversion, PyTorch FP32, CPU encode; (B) pinned uint8 upload and GPU conversion, FP16; (C) NVDEC/NVENC with ONNX Runtime; (D) the same with TensorRT; (E) D with every stage on its own thread and CUDA stream.
- **Measurement.** Warm-up discarded; runs interleaved (A, B, C, ..., A, B, C); every run in a fresh process after waiting for an idle GPU; medians with bootstrap 95% intervals. Stage times are measured over exactly the frames the frame rate is computed from.

Getting the measurement right took longer than building the pipeline, and that is the first lesson. Three times the numbers looked plausible and were wrong. Stage times did not add up to the frame time until the encoder's end-of-stream flush and the warm-up were excluded. Runs that shared a process inherited gigabytes of another configuration's GPU memory and ran at half speed. A browser animating on the same GPU halved some runs, while the same browser merely *holding* 2 GB of memory made no difference at all. The harness now isolates every run, checks the GPU is idle first, and flags anything that interfered.

## The naive profile

Variant A with the super-resolution model (`results/20261122T152334Z-exp-upload.json`): 1190 ms per frame. Of that, the model took 327 ms. Converting the *input* frame to RGB took 68 ms, and converting the 4K *output* back to NV12 in float64 NumPy took **785 ms**. Nearly three-quarters of the frame was colour conversion on the CPU. The model was not the problem.

## Fix 1: stop doing colour conversion on the CPU

Uploading the frame as uint8 from pinned memory and converting on the GPU took the input side from 68 to 3.9 ms; doing the output conversion on the GPU took it from 785 to 16 ms. Frame rate: 0.84 to 2.54 fps, 3.0x. (Variant B also switches the model to FP16; that is fix 2.)

## Fix 2: FP16

On Ampere, half precision runs on tensor cores. Model-only, PyTorch went from 2.81 to 4.85 fps, and TensorRT from 3.44 to 11.73 (`...-model-only-...-fp32.json`, `...-fp16.json`). Quality against the FP32 output: 63.8 dB for PyTorch FP16, 53.5 dB for TensorRT FP16. For an 8-bit output that is invisible.

## Fix 3: the right runtime

Same FP16 model, same input, nothing but the runtime changed (`results/20261122T143703Z-model-only-srvgg_x4-p540-fp16.json`):

| Runtime | FPS | per frame |
| --- | --- | --- |
| ONNX Runtime, CUDA provider | 4.76 | 209 ms |
| ONNX Runtime, TensorRT provider | 8.83 | 115 ms |
| TensorRT, native | 11.73 | 86 ms |

ONNX Runtime with IO binding (device pointers in and out) saved 14.7 ms per frame over passing NumPy arrays, a modest 6.6% because the model dominates. Getting ONNX Runtime onto the GPU at all was a story of its own: its current build wants CUDA 13 while PyTorch here is the CUDA 12.6 build, and without the right libraries it silently runs on the CPU. The runner asserts its active provider, so that now fails loudly.

## Fix 4: keep the frame on the GPU

Variants C to E decode with NVDEC into GPU memory, keep the frame as a CUDA tensor through conversion and inference, and encode with NVENC from GPU memory. Only compressed packets cross to the host. Two details mattered more than expected: the decoder's surfaces are pitched (rows padded beyond the width), so every plane is copied stride-aware; and the decoder recycles its surfaces, so that copy is deliberate. With TensorRT this is variant D: **10.3 fps** with super-resolution, **111 fps** for identity at 1080p (`results/20261122T122847Z-quick.json`).

## Fix 5: a fused colour kernel

At that point the identity pipeline spent 3.6 ms converting to RGB and 3.7 ms converting back, per frame, out of 9. The PyTorch version of the conversion makes several passes with float32 temporaries. I wrote one CUDA kernel per direction (one thread per pixel, or per 2x2 block for the chroma average), launched on PyTorch's current stream. Each conversion dropped to about 0.3 ms. Identity at 1080p went from 111.6 to **373.5 fps**; super-resolution from 9.77 to **11.31 fps** (`results/20261122T153207Z-exp-color.json`). That last figure is 96% of what the TensorRT engine does with no pipeline at all.

The roofline explains both numbers. I measured this card's practical ceilings: 178.6 GB/s of memory bandwidth and 14.6 TFLOPS of FP16 matrix maths. The colour conversion does about 2.8 FLOPs per byte, so it is memory-bound; the fused kernels move their bytes at 76-99 GB/s, the PyTorch version at 4.4. The model does about 283 FLOPs per byte, and TensorRT runs it at **14.5 TFLOPS: 99.5% of the measured ceiling**. There is nothing left to optimise in how it is executed, only in how much arithmetic it asks for.

## Fix 6: overlap

Running every stage on its own thread and stream (variant E) bought 16% for identity at 1080p and 3% for super-resolution (`results/20261122T154939Z-exp-overlap.json`). The small gain with the real model is not a failure of overlap: when the stages run concurrently, inference slows from 83 to 99 ms per frame and the conversions from 1.5 to 36 ms, because they now share a GPU the model already saturates. Overlap hides host work; it does not create GPU capacity. Overlapped output is byte-identical to sequential output.

## What did not work

- **INT8.** Static Q/DQ quantisation with a calibration set from the test clips, a per-layer sensitivity scan, and a mixed-precision variant keeping the eight most sensitive layers in float. The engines were *slower* than FP16 (6.9 and 5.8 fps against 11.7) and quality fell to 31.8 dB at best on real image crops (MinMax calibration: 26.2 dB). The graph quantises only convolution inputs, so activations return to FP32 between layers, while FP16 was already at the maths ceiling. The deepest layers were the most sensitive.
- **Bigger batches.** Batch 2 gave 7% more and batch 4 nothing further, for 2 GB more memory. The engine was already compute-bound.
- **Encoder presets.** Fastest and slowest NVENC presets were within noise of the default; encoding runs on its own engine at 0.6 ms per frame.
- **Deeper queues.** Depth 1, 2 or 4 made no difference.
- **Blocking synchronisation** cost about 4% of throughput in the sequential pipeline. I kept it anyway: by default CUDA spin-waits, and the waiting thread pinned a CPU core at 100% while the GPU did the work.

## Limits

One laptop GPU, synthetic clips, a single model. Every GPU-heavy run hit the power or thermal limit, so these are sustained-state numbers for a hot laptop. Results from different sessions an hour apart drifted by up to 4.4%, more than the noise within a session, so small differences between files are not meaningful. The full five-run default matrix was not run; a reduced matrix ran twice.

## The final table

The README's results block is generated from the results files by `vidpipe report` and is not reproduced here; its highlights row reads, for super-resolution at p540, **variant A 0.8 fps to the fused-kernel TensorRT pipeline 11.3 fps, 13.5x**, and for identity at 1080p **2.7 to 373.5 fps**. The commands that produce every file are in `scripts/run_benchmarks.sh`.
