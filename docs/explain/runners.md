# Runners (`vidpipe.runners`)

## How it works
A `Runner` takes a CUDA tensor `(N,3,H,W)` in its dtype and returns `(N,3,H*s,W*s)`. `TorchRunner` runs the `nn.Module` eagerly under `inference_mode`, in FP32 or FP16, and `load()` warms it up so autotune and allocation happen before timing. If `out=` is given the result is copied into it (pool friendly).

## Pending (libraries not installed, APIs not verified)
- `OrtRunner`: ONNX Runtime CUDA provider with IO binding on tensor memory; assert the provider is really active.
- `TrtRunner`: engine built through the Python API, cached per ADR 0005, tensor addresses set on existing tensors.
- Questions to answer once verified: what does IO binding avoid, what does the engine cache key contain, what does FP16 change numerically, what does the layer report show.

## Why it is built this way
One interface lets the same stages run all five variants, and lets the benchmark compare runners on identical input.

## What breaks if done the obvious way
Passing NumPy arrays through ONNX Runtime copies to and from the CPU on every frame, which is exactly the cost the GPU-resident variants exist to remove. Silently running on the CPU provider looks fine and is 10-100x slower, so providers are asserted, not assumed.

## Interview questions
1. **Why warm up in `load`?** First calls pay autotune and allocation costs that are not steady state.
2. **Why not clamp the output inside the runner?** The model's raw output is the thing being compared across runners; clamping is the colour stage's job.
3. **Why does eager mode need `out=` copies?** Eager allocates its own output; a pool buffer must be filled by copying. ORT and TensorRT can write into a bound buffer directly.
4. **What does FP16 risk?** Overflow or precision loss in deep stacks; the plan validates finite outputs and PSNR against FP32.
5. **Why is the seeded-random fallback acceptable for benchmarking?** The compute cost is identical, but every such result must record the fallback.
