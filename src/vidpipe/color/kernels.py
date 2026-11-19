"""Fused CuPy colour conversion: one pass NV12/P010 <-> planar RGB on the GPU.

Same signatures and conventions as ``vidpipe.color.torch_ops`` so a stage can swap them
(``preprocess: kernel_gpu``). Kernel source is in ``kernel_src``; this module compiles it
(CuPy RawKernel, NVRTC; verified with CuPy 14.2.0) and launches it on torch's *current*
CUDA stream through ``cupy.cuda.Stream.from_external``, so ordering with surrounding torch work
is preserved with no extra synchronisation. Tensors are shared with CuPy zero-copy.

Ownership: outputs are new tensors unless ``out`` is given. Inputs must be contiguous CUDA
tensors and stay alive until the stream finishes.

The model's constants come from ``spec.ycbcr_to_rgb_affine`` / ``rgb_to_ycbcr_affine`` (as
float32 arrays uploaded once per spec and cached).
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import torch

from vidpipe.color.kernel_src import NV12_TO_RGB, RGB_TO_NV12
from vidpipe.color.spec import ColorSpec, rgb_to_ycbcr_affine, ycbcr_to_rgb_affine

BLOCK = (32, 8, 1)
_RGB_T = {torch.float16: "__half", torch.float32: "float"}


def _options(spec: ColorSpec, rgb_dtype: torch.dtype) -> tuple[str, ...]:
    pixel = "unsigned char" if spec.bit_depth == 8 else "unsigned short"
    y_lo, y_hi = spec.y_code_range
    c_lo, c_hi = spec.c_code_range
    return (
        f"-DPIXEL_T={pixel}",
        f"-DSHIFT={0 if spec.bit_depth == 8 else 6}",
        f"-DRGB_T={_RGB_T[rgb_dtype]}",
        f"-DY_LO={float(y_lo)}f",
        f"-DY_HI={float(y_hi)}f",
        f"-DC_LO={float(c_lo)}f",
        f"-DC_HI={float(c_hi)}f",
    )


@functools.lru_cache(maxsize=32)
def _kernel(which: str, spec: ColorSpec, rgb_dtype: torch.dtype) -> Any:
    import cupy as cp

    src = NV12_TO_RGB if which == "nv12_to_rgb" else RGB_TO_NV12
    return cp.RawKernel(src, which, options=_options(spec, rgb_dtype))


@functools.lru_cache(maxsize=16)
def _constants(which: str, spec: ColorSpec, device_index: int) -> tuple[Any, Any]:
    import cupy as cp

    m, b = ycbcr_to_rgb_affine(spec) if which == "nv12_to_rgb" else rgb_to_ycbcr_affine(spec)
    with cp.cuda.Device(device_index):
        return (
            cp.asarray(np.asarray(m, dtype=np.float32).reshape(9)),
            cp.asarray(np.asarray(b, dtype=np.float32)),
        )


def _launch(
    kernel: Any, grid_w: int, grid_h: int, args: tuple[Any, ...], device: torch.device
) -> None:
    import cupy as cp

    grid = ((grid_w + BLOCK[0] - 1) // BLOCK[0], (grid_h + BLOCK[1] - 1) // BLOCK[1], 1)
    with cp.cuda.Device(device.index or 0):
        stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())
        with stream:
            kernel(grid, BLOCK, args)


def _check_cuda(t: torch.Tensor, what: str) -> None:
    if not t.is_cuda:
        raise ValueError(f"{what} must be a CUDA tensor, got {t.device}. Use torch_ops on the CPU.")
    if not t.is_contiguous():
        raise ValueError(f"{what} must be contiguous (the kernel indexes it directly).")


def semiplanar_to_rgb(
    frame: torch.Tensor,
    spec: ColorSpec,
    dtype: torch.dtype = torch.float16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """NV12/P010 ``(H*3/2, W)`` CUDA tensor to planar RGB ``(3, H, W)`` in ``dtype``."""
    _check_cuda(frame, "frame")
    expected = torch.uint8 if spec.bit_depth == 8 else torch.uint16
    if frame.dtype != expected:
        raise TypeError(f"a {spec.bit_depth}-bit frame must be {expected}, got {frame.dtype}.")
    rows, width = frame.shape
    if rows % 3 or width % 2 or (rows * 2 // 3) % 2:
        raise ValueError(f"shape {tuple(frame.shape)} is not 4:2:0 semi-planar with even H, W.")
    if dtype not in _RGB_T:
        raise TypeError(f"output dtype must be float16 or float32, got {dtype}.")
    height = rows * 2 // 3
    if out is None:
        out = torch.empty((3, height, width), dtype=dtype, device=frame.device)
    else:
        _check_cuda(out, "out")
        if tuple(out.shape) != (3, height, width) or out.dtype != dtype:
            raise ValueError(
                f"out must be {(3, height, width)} {dtype}, got {tuple(out.shape)} {out.dtype}."
            )
    m, b = _constants("nv12_to_rgb", spec, frame.device.index or 0)
    kernel = _kernel("nv12_to_rgb", spec, dtype)
    args = (
        _ptr(frame),
        _ptr(out),
        np.int64(height), np.int64(width), np.int64(width),
        m, b,
    )  # fmt: skip
    _launch(kernel, width, height, args, frame.device)
    return out


def rgb_to_semiplanar(
    rgb: torch.Tensor, spec: ColorSpec, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Planar RGB ``(3, H, W)`` float16/float32 CUDA tensor to NV12/P010 ``(H*3/2, W)``."""
    _check_cuda(rgb, "rgb")
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"expected planar RGB of shape (3, H, W), got {tuple(rgb.shape)}.")
    if rgb.dtype not in _RGB_T:
        raise TypeError(f"rgb must be float16 or float32, got {rgb.dtype}.")
    height, width = rgb.shape[1], rgb.shape[2]
    if height % 2 or width % 2:
        raise ValueError(f"4:2:0 needs even dimensions, got {width}x{height}.")
    dtype = torch.uint8 if spec.bit_depth == 8 else torch.uint16
    shape = (height * 3 // 2, width)
    if out is None:
        out = torch.empty(shape, dtype=dtype, device=rgb.device)
    else:
        _check_cuda(out, "out")
        if tuple(out.shape) != shape or out.dtype != dtype:
            raise ValueError(f"out must be {shape} {dtype}, got {tuple(out.shape)} {out.dtype}.")
    m, b = _constants("rgb_to_nv12", spec, rgb.device.index or 0)
    kernel = _kernel("rgb_to_nv12", spec, rgb.dtype)
    args = (_ptr(rgb), _ptr(out), np.int64(height), np.int64(width), np.int64(width), m, b)
    _launch(kernel, width // 2, height // 2, args, rgb.device)
    return out


def _ptr(t: torch.Tensor) -> Any:
    """A CuPy array sharing ``t``'s memory (zero-copy via ``__cuda_array_interface__``)."""
    import cupy as cp

    return cp.asarray(t)
