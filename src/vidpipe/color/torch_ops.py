"""PyTorch-op colour conversion: NV12/P010 <-> planar RGB (several simple passes).

Same conventions as ``vidpipe.color.reference`` (the NumPy truth): nearest
chroma upsampling, 2x2 mean downsampling before quantisation, ``floor(x+0.5)``
rounding, clip to the legal code range, constants from ``spec`` affine maps.
Arithmetic is done in float32 and cast at the end, so FP16 output differs from
the reference only by FP16 rounding (<= 2**-11 relative, ~0.0005 near 1.0).

Layouts: frame ``(H*3//2, W)`` uint8 (NV12) or uint16 (P010, MSB-aligned);
RGB ``(3, H, W)`` normalised [0, 1]. Works on CPU and CUDA tensors; device
follows the input. Ownership: new tensors are returned unless ``out`` is given,
in which case the result is written to ``out`` (pool-friendly) and returned.
"""

from __future__ import annotations

import torch

from vidpipe.color.spec import ColorSpec, rgb_to_ycbcr_affine, ycbcr_to_rgb_affine

P010_SHIFT = 6


def strip_pitch(surface: torch.Tensor, height: int, width: int, pitch: int) -> torch.Tensor:
    """Return a contiguous ``(H*3//2, W)`` view-copy of a pitched decoder surface.

    ``surface`` holds ``height`` luma rows then ``height//2`` chroma rows, each
    ``pitch`` elements long (``pitch >= width``). Padding columns are dropped.
    """
    rows = height * 3 // 2
    if pitch < width:
        raise ValueError(f"pitch {pitch} is smaller than width {width}.")
    if surface.numel() < rows * pitch:
        raise ValueError(
            f"surface has {surface.numel()} elements, needs {rows * pitch} for {rows} rows "
            f"of pitch {pitch}."
        )
    return surface.reshape(-1)[: rows * pitch].reshape(rows, pitch)[:, :width].contiguous()


def _check_frame(frame: torch.Tensor, spec: ColorSpec) -> tuple[int, int]:
    expected = torch.uint8 if spec.bit_depth == 8 else torch.uint16
    if frame.dtype != expected:
        raise TypeError(f"a {spec.bit_depth}-bit frame must be {expected}, got {frame.dtype}.")
    if frame.ndim != 2:
        raise ValueError(f"expected a 2-D (H*3/2, W) frame, got shape {tuple(frame.shape)}.")
    rows, width = frame.shape
    if rows % 3 or width % 2 or (rows * 2 // 3) % 2:
        raise ValueError(f"shape {tuple(frame.shape)} is not 4:2:0 semi-planar with even H, W.")
    return rows * 2 // 3, width


def _finish(result: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    if out is None:
        return result
    if out.shape != result.shape or out.dtype != result.dtype:
        raise ValueError(
            f"out has shape/dtype {tuple(out.shape)}/{out.dtype}, expected "
            f"{tuple(result.shape)}/{result.dtype}."
        )
    out.copy_(result)
    return out


def semiplanar_to_rgb(
    frame: torch.Tensor,
    spec: ColorSpec,
    dtype: torch.dtype = torch.float16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """NV12/P010 ``(H*3/2, W)`` to planar RGB ``(3, H, W)`` in ``dtype``, range [0, 1]."""
    height, width = _check_frame(frame, spec)
    shift = P010_SHIFT if spec.bit_depth == 10 else 0
    wide = frame.to(torch.int32) >> shift
    y = wide[:height].to(torch.float32)
    uv = wide[height:].reshape(height // 2, width // 2, 2).to(torch.float32)
    cb = uv[..., 0].repeat_interleave(2, 0).repeat_interleave(2, 1)
    cr = uv[..., 1].repeat_interleave(2, 0).repeat_interleave(2, 1)
    m, bias = ycbcr_to_rgb_affine(spec)
    rgb = torch.stack(
        [m[c][0] * y + m[c][1] * cb + m[c][2] * cr + bias[c] for c in range(3)]
    ).clamp_(0.0, 1.0)
    return _finish(rgb.to(dtype), out)


def rgb_to_semiplanar(
    rgb: torch.Tensor, spec: ColorSpec, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Planar RGB ``(3, H, W)`` float to NV12/P010 ``(H*3/2, W)``. Input is clipped to [0, 1]."""
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"expected planar RGB of shape (3, H, W), got {tuple(rgb.shape)}.")
    height, width = rgb.shape[1], rgb.shape[2]
    if height % 2 or width % 2:
        raise ValueError(f"4:2:0 needs even dimensions, got {width}x{height}.")
    x = rgb.to(torch.float32).clamp(0.0, 1.0)
    m, bias = rgb_to_ycbcr_affine(spec)
    planes = [m[c][0] * x[0] + m[c][1] * x[1] + m[c][2] * x[2] + bias[c] for c in range(3)]

    def quant(p: torch.Tensor, lo_hi: tuple[int, int]) -> torch.Tensor:
        return torch.floor(p + 0.5).clamp_(lo_hi[0], lo_hi[1])

    def box(p: torch.Tensor) -> torch.Tensor:
        return p.reshape(height // 2, 2, width // 2, 2).mean(dim=(1, 3))

    y_code = quant(planes[0], spec.y_code_range)
    cb_code = quant(box(planes[1]), spec.c_code_range)
    cr_code = quant(box(planes[2]), spec.c_code_range)
    chroma = torch.stack([cb_code, cr_code], dim=-1).reshape(height // 2, width)
    wide = torch.cat([y_code, chroma], dim=0).to(torch.int32)
    result = (wide << P010_SHIFT).to(torch.uint16) if spec.bit_depth == 10 else wide.to(torch.uint8)
    return _finish(result, out)
