# Colour conversion (`vidpipe.color`)

## How it works
Video is stored as Y'CbCr 4:2:0; models want RGB. `spec.py` defines the matrix, range and bit depth and derives one affine map `rgb = M·[Y,Cb,Cr] + bias` from them (offsets and scales folded in). `reference.py` is the NumPy ground truth. `torch_ops.py` is the multi-pass GPU version. `kernel_src.py` is pending (fused CUDA kernel, needs CuPy). Chroma is upsampled nearest-neighbour and downsampled by the 2x2 mean; quantisation is `floor(x + 0.5)` with a clip to the legal code range.

## Why it is built this way
The reference is slow but obviously right and hand-checkable (pure red, green, blue, white, black, one arbitrary colour per matrix and range). Every faster implementation is tested against it, so a wrong coefficient cannot hide. All implementations read their constants from the same functions.

## What breaks if done the obvious way
- Assuming BT.601 or full range: colours shift slightly; no crash, so it survives review. The matrix and range are read from stream metadata, and the fallback is stated, not silent.
- `rint` instead of `floor(x+0.5)`: ties round to even and differ between implementations.
- Using 32-bit `int` for a byte offset in a kernel: overflows on large frames (CLAUDE.md rule).
- Reading a decoder surface as if the row length equalled the width: surfaces are pitched; `strip_pitch` handles it explicitly.
- Forgetting P010 stores the 10-bit code in the high bits: values are 64x too large.

## Interview questions
1. **Why limited range 16-235?** Legacy broadcast headroom; ignoring it crushes blacks or clips whites.
2. **What does 4:2:0 lose, and does the round trip preserve it?** Chroma resolution; only block-constant chroma round-trips exactly, so tests use that for tight bounds.
3. **Why fold offsets into one affine map?** One multiply-add per channel, and one source of constants for three implementations.
4. **How are the FP16 results validated?** Computation is in float32 and cast; the test bounds the error at about half-precision rounding against the float64 reference.
5. **Why a fused kernel at all?** The multi-pass version reads and writes the frame several times; a memory-bound conversion is limited by bytes moved, so one pass is the hypothesis to measure. Not measured yet.
