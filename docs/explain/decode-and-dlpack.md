# Decode and zero-copy hand-off (`vidpipe.io`)

## How it works
Two decoders implement one `Decoder` protocol and yield the same frame layout: semi-planar 4:2:0 `(H*3//2, W)`, uint8 NV12 for 8-bit or uint16 MSB-aligned P010 for 10-bit.

- `CpuDecoder` (PyAV) converts each FFmpeg frame and copies every plane row by row with `plane_to_array`, because FFmpeg rows are `line_size` bytes long, usually more than the width.
- `NvDecoder` (PyNvVideoCodec 2.2.4) demuxes packets, decodes on NVDEC and gets each frame as two CUDA-array-interface plane views: luma `[H, W, 1]` and interleaved chroma `[H/2, W/2, 2]`, each with explicit strides (the row pitch). `torch.as_tensor(view)` aliases that memory with no copy; `copy_planes_to_semiplanar` then copies it into a tensor the caller owns, honouring the strides. That one device-to-device copy is deliberate: the decoder recycles its surfaces.

Encoders mirror this: `CpuEncoder` (libx264/libx265 through PyAV) and `NvEncoder` (NVENC). NVENC takes an object whose `cuda()` returns the plane views, so a torch tensor is wrapped (`_PlaneFrame`) without copying. Packets are muxed with the input's pts.

Stream metadata (size, rate, time base, colour matrix and range) always comes from one PyAV `probe`, because the NVDEC demuxer reports colour as unspecified for files PyAV reads as BT.709 limited.

## Facts established by running it (not from documentation)
- `Decode(PacketData())` drains the decoder's latency frames; without it the last frames are lost.
- The frame's `getPTS()` is the stream pts, so timestamps survive exactly.
- NVENC's returned `timestamp` is a frame counter, not our pts; pts are mapped by order with B-frames off, and the counter is checked.
- Importing PyNvVideoCodec before torch breaks torch (its bundled `cudart64_12.dll` wins).
- NVENC minimum size on this card: 129x33 HEVC, 145x49 H.264.

## Why it is built this way
The CPU decoder is both the baseline (variants A, B) and the reference: the GPU decoder's planes must equal it within one code value, tested at widths such as 100 and 130 that force padding.

## What breaks if done the obvious way
- Assuming `line_size == width` (or that the CAI stride equals the width) shears the picture on unaligned widths.
- Regenerating timestamps from a frame counter breaks the "timestamps identical" check and variable-frame-rate input.
- Keeping a view of the decoder surface instead of copying: the next `Decode` call overwrites it.
- Forgetting the drain: frame count out is short by the decoder latency.

## Interview questions
1. **What is pitch and where does it come from here?** The row stride in bytes. FFmpeg exposes it as `line_size`; NVDEC as the first CAI stride. Code must use it, not the width.
2. **Why copy a decoded frame if the goal is zero-copy?** Zero host copies is the goal. One device copy per frame decouples our buffer's lifetime from the decoder's surface pool, which is otherwise reused under us.
3. **How are timestamps kept exact through NVENC?** pts are queued in input order; with B-frames disabled the encoder emits packets in that order, and its frame counter is verified against the queue.
4. **Why take metadata from PyAV rather than the NVDEC demuxer?** The demuxer reported unspecified colour for BT.709-tagged files; a single source of truth avoids two components disagreeing about colour.
5. **How do you prove the hardware engines were used?** NVML decoder and encoder utilisation are sampled during the run and must be non-zero; a software fallback would leave them at zero.
