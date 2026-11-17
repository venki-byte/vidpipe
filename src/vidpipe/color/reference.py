"""CPU reference colour conversion in NumPy: NV12 / P010 <-> planar RGB.

This is the definition of "correct" for the project. Every GPU implementation
is tested against it. It is written for clarity, in float64, with no attempt at
speed.

Layouts
-------
* Semi-planar 4:2:0 (NV12, P010): one array of shape ``(H * 3 // 2, W)``. Rows
  ``0..H-1`` are luma. Rows ``H..`` hold interleaved chroma: ``Cb`` at even
  columns, ``Cr`` at odd columns, one pair per 2x2 block of luma.
  NV12 is ``uint8``. P010 is ``uint16`` with the 10-bit code value in the *high*
  bits (``code << 6``), as produced by decoders.
* RGB: planar ``(3, H, W)``, ``float32``, normalised to ``[0, 1]``.

The conversion rules (nearest chroma upsampling, 2x2 mean downsampling,
``floor(x + 0.5)`` rounding) are stated in ``vidpipe.color.spec``.

Device: CPU. Ownership: inputs are never modified; every function returns a new
array that the caller owns.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from vidpipe.color.spec import ColorSpec, rgb_to_ycbcr_affine, ycbcr_to_rgb_affine

U8 = npt.NDArray[np.uint8]
U16 = npt.NDArray[np.uint16]
F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
FloatArray = npt.NDArray[np.floating[Any]]

P010_SHIFT = 6  # P010 stores a 10-bit code in the high bits of a 16-bit word.


def _check_semiplanar(frame: npt.NDArray[np.generic], spec: ColorSpec) -> tuple[int, int]:
    """Validate a semi-planar 4:2:0 frame and return ``(height, width)`` of the luma."""
    expected = np.uint8 if spec.bit_depth == 8 else np.uint16
    if frame.dtype != expected:
        raise TypeError(
            f"a {spec.bit_depth}-bit frame must be {np.dtype(expected).name}, got "
            f"{frame.dtype.name}. Pass a ColorSpec whose bit_depth matches the frame."
        )
    if frame.ndim != 2:
        raise ValueError(f"expected a 2-D (H*3/2, W) frame, got shape {frame.shape}.")
    rows, width = frame.shape
    if rows % 3 != 0 or width % 2 != 0 or (rows * 2 // 3) % 2 != 0:
        raise ValueError(
            f"shape {frame.shape} is not a 4:2:0 semi-planar frame: it must be "
            "(H*3/2, W) with even H and W."
        )
    return rows * 2 // 3, width


def split_planes(
    frame: npt.NDArray[np.generic], spec: ColorSpec
) -> tuple[npt.NDArray[np.generic], npt.NDArray[np.generic]]:
    """Split a semi-planar frame into views: luma ``(H, W)`` and chroma ``(H/2, W/2, 2)``."""
    height, width = _check_semiplanar(frame, spec)
    return frame[:height], frame[height:].reshape(height // 2, width // 2, 2)


def semiplanar_to_rgb(frame: npt.NDArray[np.generic], spec: ColorSpec) -> F32:
    """Convert NV12 (8-bit) or P010 (10-bit) to planar RGB.

    Input: ``(H*3/2, W)`` ``uint8`` (NV12) or ``uint16`` (P010, MSB-aligned).
    Output: ``(3, H, W)`` ``float32`` in ``[0, 1]``. Device: CPU.
    """
    y_plane, uv = split_planes(frame, spec)
    shift = P010_SHIFT if spec.bit_depth == 10 else 0
    y = (y_plane.astype(np.uint16) >> shift).astype(np.float64)
    c = (uv.astype(np.uint16) >> shift).astype(np.float64)
    # Nearest-neighbour chroma upsampling: each sample covers a 2x2 luma block.
    cb = np.repeat(np.repeat(c[..., 0], 2, axis=0), 2, axis=1)
    cr = np.repeat(np.repeat(c[..., 1], 2, axis=0), 2, axis=1)
    m, bias = ycbcr_to_rgb_affine(spec)
    rgb = np.empty((3, *y.shape), dtype=np.float64)
    for ch in range(3):
        rgb[ch] = m[ch][0] * y + m[ch][1] * cb + m[ch][2] * cr + bias[ch]
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _quantise(x: F64, lo: int, hi: int) -> F64:
    """``floor(x + 0.5)`` then clip to the legal code range."""
    return np.asarray(np.clip(np.floor(x + 0.5), lo, hi), dtype=np.float64)


def rgb_to_semiplanar(rgb: FloatArray, spec: ColorSpec) -> U8 | U16:
    """Convert planar RGB to NV12 (8-bit) or P010 (10-bit).

    Input: ``(3, H, W)`` float in ``[0, 1]`` (values outside are clipped), even
    ``H`` and ``W``. Output: ``(H*3/2, W)`` ``uint8`` (NV12) or ``uint16`` (P010,
    MSB-aligned). Device: CPU.
    """
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"expected planar RGB of shape (3, H, W), got {rgb.shape}.")
    height, width = rgb.shape[1], rgb.shape[2]
    if height % 2 or width % 2:
        raise ValueError(
            f"4:2:0 needs even dimensions, got {width}x{height}. Crop or pad by one pixel."
        )
    x = np.clip(rgb.astype(np.float64), 0.0, 1.0)
    m, bias = rgb_to_ycbcr_affine(spec)
    y = m[0][0] * x[0] + m[0][1] * x[1] + m[0][2] * x[2] + bias[0]
    cb = m[1][0] * x[0] + m[1][1] * x[1] + m[1][2] * x[2] + bias[1]
    cr = m[2][0] * x[0] + m[2][1] * x[1] + m[2][2] * x[2] + bias[2]

    def box(plane: F64) -> F64:
        # Mean of each 2x2 block, taken before quantisation.
        blocks = plane.reshape(height // 2, 2, width // 2, 2)
        return np.asarray(blocks.mean(axis=(1, 3)), dtype=np.float64)

    dtype = np.uint8 if spec.bit_depth == 8 else np.uint16
    out = np.empty((height * 3 // 2, width), dtype=dtype)
    out[:height] = _quantise(y, *spec.y_code_range)
    chroma = out[height:].reshape(height // 2, width // 2, 2)
    chroma[..., 0] = _quantise(box(cb), *spec.c_code_range)
    chroma[..., 1] = _quantise(box(cr), *spec.c_code_range)
    if spec.bit_depth == 10:
        out <<= P010_SHIFT
    return out


def rgb_float_to_u8(rgb: FloatArray) -> U8:
    """Quantise normalised RGB to ``uint8`` with the project rounding rule."""
    return np.clip(np.floor(rgb.astype(np.float64) * 255.0 + 0.5), 0, 255).astype(np.uint8)
