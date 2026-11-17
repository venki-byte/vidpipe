# ADR 0006 — Colour handling: metadata first, stated fallbacks, one set of conventions

Status: accepted (Phase 1)

## Context

Converting Y'CbCr to RGB needs three facts the pixel data does not carry: the matrix
(BT.601 or BT.709), the range (limited or full) and the bit depth. Getting any of them wrong
does not crash; it produces a picture that is slightly too green or too washed out, which is
exactly the kind of bug that survives review. Three implementations of each direction exist
in this repository (NumPy reference, PyTorch ops, fused CUDA kernel) and they must agree.

Chroma subsampling adds two more choices: how 4:2:0 chroma is upsampled to full resolution,
and how full-resolution chroma is reduced back.

## Decision

1. **Read the matrix and range from the stream metadata.** `resolve_color_spec` maps the
   container/codec tags to a `ColorSpec`.
2. **Fallback when untagged**, recorded as an assumption in the log and in the result's
   `fallbacks` list, never silent: matrix is BT.709 when height ≥ 720, BT.601 below; range is
   limited.
3. **A tagged but unsupported matrix (for example BT.2020) is an error.** Guessing there would
   be a silent wrong answer.
4. **One source of constants.** All implementations take their coefficients from
   `ycbcr_to_rgb_affine` / `rgb_to_ycbcr_affine` in `vidpipe.color.spec`. The offsets and
   scales are folded into a single affine map `rgb = M·[Y, Cb, Cr] + bias`.
5. **Conventions, identical everywhere:**
   - RGB is planar `(3, H, W)`, normalised to `[0, 1]`, still gamma-encoded. No transfer
     function or primaries conversion is performed.
   - Chroma upsampling is nearest-neighbour (each chroma sample covers its 2×2 luma block).
   - Chroma downsampling is the mean of each 2×2 block, taken before quantisation.
   - Quantisation is `floor(x + 0.5)` then a clip to the legal code range.
6. **Test clips are generated with explicit tags** (BT.709, limited), so the benchmark never
   depends on the fallback rule.

## Alternatives considered

- **Bilinear chroma upsampling with correct siting (left-sited for MPEG-2/H.264).** More
  accurate on real footage with sharp colour edges. Rejected for now because the purpose of
  conversion here is to be provably identical across three implementations, and nearest/box is
  the pair that is exactly its own inverse for block-constant chroma, which makes round-trip
  tests tight (±2 levels). It is a known limit, stated in the README limits section.
- **`rint` (round half to even) for quantisation.** It is NumPy's default but is awkward in a
  CUDA kernel and gains nothing. `floor(x + 0.5)` is one instruction and unambiguous.
- **Using swscale (through PyAV) as the reference.** It is fast and widely used, but its
  result depends on flags and version, so it cannot define "correct" for a unit test with a
  hand-checkable table.
- **Always assuming BT.709.** Simple, and right for the generated clips, but wrong for SD
  material, and it hides the question instead of answering it.

## Consequences

- Colour-bar tests can demand ±2 levels per channel through a full round trip.
- Results on real footage will show slightly blockier chroma edges than a player that
  upsamples bilinearly. This affects every variant equally, so it does not bias the benchmark.
- 10-bit input uses the same code path with a different `ColorSpec`; P010 words are shifted
  right by 6 before the affine map.
