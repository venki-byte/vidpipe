"""Fused CuPy kernels against the NumPy reference and the Torch ops."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("cupy")

from vidpipe.color import kernels
from vidpipe.color import reference as ref
from vidpipe.color import torch_ops as ops
from vidpipe.color.spec import ColorSpec, Matrix, Range

pytestmark = pytest.mark.gpu
SPECS = [ColorSpec(m, r) for m in (Matrix.BT601, Matrix.BT709) for r in (Range.LIMITED, Range.FULL)]
SIZES = [
    (18, 26),
    (66, 130),
    (270, 480),
    (1080, 1920),
]  # none of the small ones is a multiple of 16


def _frame(h: int, w: int, spec: ColorSpec) -> np.ndarray:
    rng = np.random.default_rng(h * w)
    return ref.rgb_to_semiplanar(rng.random((3, h, w), dtype=np.float32), spec)


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize(("h", "w"), SIZES)
def test_to_rgb_matches_reference(spec: ColorSpec, h: int, w: int) -> None:
    nv12 = _frame(h, w, spec)
    want = ref.semiplanar_to_rgb(nv12, spec)
    f32 = kernels.semiplanar_to_rgb(torch.from_numpy(nv12).cuda(), spec, torch.float32)
    f16 = kernels.semiplanar_to_rgb(torch.from_numpy(nv12).cuda(), spec, torch.float16)
    torch.cuda.synchronize()
    assert np.abs(f32.cpu().numpy() - want).max() < 1e-5  # float32 vs float64 arithmetic
    assert np.abs(f16.float().cpu().numpy() - want).max() < 1e-3  # half-precision rounding


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize(("h", "w"), SIZES)
def test_to_nv12_matches_reference_within_one_code(spec: ColorSpec, h: int, w: int) -> None:
    rng = np.random.default_rng(h + w)
    rgb = rng.random((3, h, w), dtype=np.float32)
    want = ref.rgb_to_semiplanar(rgb, spec).astype(np.int32)
    got = (
        kernels.rgb_to_semiplanar(torch.from_numpy(rgb).cuda(), spec).cpu().numpy().astype(np.int32)
    )
    assert np.abs(got - want).max() <= 1  # float32 rounding can flip a value on a .5 boundary
    assert (got != want).mean() < 1e-3


@pytest.mark.parametrize("spec", SPECS[:2])
def test_kernels_agree_with_torch_ops(spec: ColorSpec) -> None:
    nv12 = torch.from_numpy(_frame(66, 130, spec)).cuda()
    a = kernels.semiplanar_to_rgb(nv12, spec, torch.float32)
    b = ops.semiplanar_to_rgb(nv12, spec, torch.float32)
    assert float((a - b).abs().max()) < 1e-5
    rgb = torch.rand(3, 66, 130, device="cuda")
    d = (kernels.rgb_to_semiplanar(rgb, spec).int() - ops.rgb_to_semiplanar(rgb, spec).int()).abs()
    assert int(d.max()) <= 1


def test_ten_bit_both_directions() -> None:
    spec = ColorSpec(Matrix.BT709, Range.LIMITED, 10)
    rng = np.random.default_rng(5)
    rgb = rng.random((3, 18, 26), dtype=np.float32)
    want = ref.rgb_to_semiplanar(rgb, spec).astype(np.int32)
    got = kernels.rgb_to_semiplanar(torch.from_numpy(rgb).cuda(), spec)
    assert got.dtype == torch.uint16
    assert np.abs(got.cpu().numpy().astype(np.int32) - want).max() <= 1 << 6  # one 10-bit code
    back = kernels.semiplanar_to_rgb(got, spec, torch.float32).cpu().numpy()
    assert np.abs(back - ref.semiplanar_to_rgb(got.cpu().numpy(), spec)).max() < 1e-5


def test_fp16_input_to_nv12_and_out_buffers() -> None:
    spec = SPECS[3]
    rgb = torch.rand(3, 18, 26, device="cuda", dtype=torch.float16)
    out = torch.empty(27, 26, dtype=torch.uint8, device="cuda")
    assert kernels.rgb_to_semiplanar(rgb, spec, out=out) is out
    want = ref.rgb_to_semiplanar(rgb.float().cpu().numpy(), spec).astype(int)
    assert np.abs(out.cpu().numpy().astype(int) - want).max() <= 1
    rgb_out = torch.empty(3, 18, 26, dtype=torch.float16, device="cuda")
    assert kernels.semiplanar_to_rgb(out, spec, torch.float16, out=rgb_out) is rgb_out


def test_validation_errors() -> None:
    spec = SPECS[0]
    with pytest.raises(ValueError, match="CUDA tensor"):
        kernels.semiplanar_to_rgb(torch.zeros(27, 26, dtype=torch.uint8), spec)
    with pytest.raises(TypeError, match="uint8"):
        kernels.semiplanar_to_rgb(torch.zeros(27, 26, dtype=torch.int16, device="cuda"), spec)
    with pytest.raises(ValueError, match="even"):
        kernels.rgb_to_semiplanar(torch.zeros(3, 3, 4, device="cuda"), spec)
    with pytest.raises(ValueError, match="out must be"):
        kernels.semiplanar_to_rgb(
            torch.zeros(27, 26, dtype=torch.uint8, device="cuda"),
            spec,
            out=torch.empty(3, 2, 2, dtype=torch.float16, device="cuda"),
        )


def test_runs_on_the_current_torch_stream_without_extra_sync() -> None:
    spec = SPECS[3]
    s = torch.cuda.Stream()
    # In-gamut mid-range colours: the RGB clamp (which clips saturated YCbCr) never triggers.
    rng = np.random.default_rng(9)
    small = 0.25 + 0.5 * rng.random((3, 135, 240), dtype=np.float32)
    smooth = np.repeat(np.repeat(small, 2, axis=1), 2, axis=2)  # block-constant chroma
    nv12 = torch.from_numpy(ref.rgb_to_semiplanar(smooth, spec)).cuda()
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        rgb = kernels.semiplanar_to_rgb(nv12, spec, torch.float32)
        back = kernels.rgb_to_semiplanar(rgb, spec)  # ordered after the first kernel on stream s
    s.synchronize()
    d = (back.int() - nv12.int()).abs()
    assert int(d.max()) <= 2  # a YCbCr -> RGB -> YCbCr round trip, within 2 codes
