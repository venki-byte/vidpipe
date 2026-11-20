# Colour conversion (`vidpipe.color`)

## How it works
Video is stored as Y'CbCr 4:2:0; models want RGB. `spec.py` defines the matrix, range and bit depth and derives one affine map `rgb = M·[Y,Cb,Cr] + bias` from them (offsets and scales folded in). Three implementations share those constants:

- `reference.py`: NumPy in float64, the ground truth.
- `torch_ops.py`: several simple PyTorch passes, CPU or GPU.
- `kernels.py` + `kernel_src.py`: two fused CUDA kernels compiled by CuPy (NVRTC). `nv12_to_rgb` runs one thread per pixel: one luma read, the 2x2 block's chroma pair, a 3x3 multiply-add, clamp, three planar FP16 writes. `rgb_to_nv12` runs one thread per 2x2 block: four RGB reads, four luma writes, one mean-chroma pair. All indices and byte offsets are `long long`. Kernels launch on torch's current stream through `cupy.cuda.Stream.from_external`, and tensors are shared with CuPy zero-copy.

Chroma is upsampled nearest-neighbour and downsampled by the 2x2 mean; quantisation is `floor(x + 0.5)` with a clip to the legal code range.

## Why it is built this way
The reference is slow but obviously right and hand-checkable (pure red, green, blue, white, black, one arbitrary colour per matrix and range). Every faster implementation is tested against it: to RGB within 1e-5 (FP32) or 1e-3 (FP16), to NV12 within one code value, on sizes that are not multiples of 16 and at 1080p. All implementations read their constants from the same functions.

## Two measured properties worth knowing
- **Gamut clipping.** Legal Y'CbCr values can lie outside the RGB cube. Converting through RGB clamps them; on the saturated `testsrc2` pattern that alone costs about 38 dB of luma PSNR. An identity pipeline through RGB is therefore not lossless for saturated content.
- **Quantisation bound.** One 8-bit limited-range Cb code step moves blue by 2(1-Kb)*255/224 = 2.1 RGB levels, so a YCbCr -> RGB -> YCbCr round trip can be off by about 3 RGB levels in the worst case. "Within 2 levels" is not attainable in general.

## What breaks if done the obvious way
- Assuming BT.601 or full range: colours shift slightly; no crash, so it survives review. The matrix and range are read from stream metadata, and the fallback is stated, not silent.
- `rint` instead of `floor(x+0.5)`: ties round to even and differ between implementations.
- Using 32-bit `int` for a byte offset in a kernel: overflows on large frames.
- Launching CuPy kernels on CuPy's own stream: they race with the torch work around them. Passing torch's current stream keeps ordering without a synchronise.
- Forgetting P010 stores the 10-bit code in the high bits: values are 64x too large.

## Interview questions
1. **Why limited range 16-235?** Legacy broadcast headroom; ignoring it crushes blacks or clips whites.
2. **Why is an RGB identity pipeline not lossless?** Out-of-gamut Y'CbCr is clamped in RGB, and 8-bit re-quantisation adds up to about 3 levels of error.
3. **Why fold offsets into one affine map?** One multiply-add per channel, and one source of constants for three implementations.
4. **Why is the conversion memory-bound, and what does that imply?** A few FLOPs per byte moved: its speed is bytes divided by bandwidth, so the win of fusing is fewer passes over memory. The roofline note in `docs/perf-log.md` has the measured numbers.
5. **Why one thread per 2x2 block for RGB -> NV12?** The block shares one chroma pair; a thread per block computes the mean without atomics or a second pass.
