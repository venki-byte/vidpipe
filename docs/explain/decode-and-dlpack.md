# Decode and DLPack (`vidpipe.io`)

## How it works (CPU path, written; untested until PyAV is installed)
`CpuDecoder` decodes through PyAV and converts each frame to semi-planar `(H*3//2, W)` NV12 (uint8) or P010 (uint16). FFmpeg planes are `line_size` bytes per row, usually more than the width, so `plane_to_array` copies row by row and drops the padding. Frames keep the stream's own pts; `read_all_times` compares exact fractions so a rescaled time base does not look like a timestamp change.

## Pending: NVDEC and DLPack (PyNvVideoCodec not installed)
Questions to answer once its API is verified: what pixel format and pitch does a decoded surface have; does `__dlpack__` hand over ownership or share it, and for how long is the pointer valid; which stream is the surface on; what is the cost of the hand-off.

## Why it is built this way
The CPU decoder is both the baseline (variants A, B) and the reference the GPU decoder is tested against (luma plane exact or within 1).

## What breaks if done the obvious way
Assuming `line_size == width` shears the picture on any width that is not a multiple of the alignment. Regenerating timestamps from a counter hides variable-frame-rate sources and breaks the "timestamps identical" check.

## Interview questions
1. **What is pitch and why does it exist?** Row stride in bytes, padded for alignment; the width is only the visible part.
2. **Why NV12?** Hardware decoders output it natively: a full luma plane then interleaved Cb/Cr at half resolution.
3. **How do you keep timestamps exact?** Carry the input pts and time base through every stage and set them explicitly on the encoder.
4. **Why compare times as fractions?** The container may express the same instants in a different time base.
5. **What does zero-copy mean for a decoded frame?** The CUDA tensor aliases the decoder's surface memory; it is only safe while the surface is not recycled.
