"""Torch-op colour conversion against the NumPy reference (CPU tensors)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vidpipe.color import reference as ref
from vidpipe.color import torch_ops as ops
from vidpipe.color.spec import ColorSpec, Matrix, Range

SPECS = [ColorSpec(m, r) for m in (Matrix.BT601, Matrix.BT709) for r in (Range.LIMITED, Range.FULL)]
SIZES = [(18, 26), (66, 130), (270, 480)]  # not multiples of 16


def _random_frame(h: int, w: int, spec: ColorSpec, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rgb = rng.random((3, h, w), dtype=np.float32)
    return ref.rgb_to_semiplanar(rgb, spec)


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize(("h", "w"), SIZES)
def test_to_rgb_matches_reference_fp32(spec: ColorSpec, h: int, w: int) -> None:
    frame = _random_frame(h, w, spec)
    want = ref.semiplanar_to_rgb(frame, spec)
    got = ops.semiplanar_to_rgb(torch.from_numpy(frame), spec, torch.float32).numpy()
    assert np.abs(got - want).max() < 1e-5  # float32 vs float64 arithmetic


@pytest.mark.parametrize("spec", SPECS)
def test_to_rgb_fp16_within_half_precision(spec: ColorSpec) -> None:
    frame = _random_frame(66, 130, spec)
    want = ref.semiplanar_to_rgb(frame, spec)
    got = ops.semiplanar_to_rgb(torch.from_numpy(frame), spec, torch.float16)
    assert got.dtype == torch.float16
    assert np.abs(got.float().numpy() - want).max() < 1e-3


@pytest.mark.parametrize("spec", SPECS)
@pytest.mark.parametrize(("h", "w"), SIZES)
def test_to_nv12_matches_reference_within_one_code(spec: ColorSpec, h: int, w: int) -> None:
    # float32 vs float64 can flip a value sitting exactly on a .5 rounding boundary.
    rng = np.random.default_rng(1)
    rgb = rng.random((3, h, w), dtype=np.float32)
    want = ref.rgb_to_semiplanar(rgb, spec).astype(np.int32)
    got = ops.rgb_to_semiplanar(torch.from_numpy(rgb), spec).numpy().astype(np.int32)
    assert np.abs(got - want).max() <= 1
    assert (got != want).mean() < 0.001


def test_p010_both_directions() -> None:
    spec = ColorSpec(Matrix.BT709, Range.LIMITED, 10)
    rng = np.random.default_rng(2)
    rgb = rng.random((3, 18, 26), dtype=np.float32)
    want = ref.rgb_to_semiplanar(rgb, spec).astype(np.int32)
    got = ops.rgb_to_semiplanar(torch.from_numpy(rgb), spec)
    assert got.dtype == torch.uint16
    assert np.abs(got.numpy().astype(np.int32) - want).max() <= 1 << 6  # one 10-bit code
    back = ops.semiplanar_to_rgb(got, spec, torch.float32).numpy()
    want_back = ref.semiplanar_to_rgb(got.numpy(), spec)
    assert np.abs(back - want_back).max() < 1e-5


def test_out_buffer_is_used_and_validated() -> None:
    spec = SPECS[3]
    frame = torch.from_numpy(_random_frame(18, 26, spec))
    out = torch.empty(3, 18, 26, dtype=torch.float16)
    assert ops.semiplanar_to_rgb(frame, spec, torch.float16, out=out) is out
    with pytest.raises(ValueError, match="out has shape"):
        ops.semiplanar_to_rgb(frame, spec, torch.float32, out=out)


def test_strip_pitch() -> None:
    h, w, pitch = 4, 6, 8
    rows = h * 3 // 2
    surface = torch.arange(rows * pitch, dtype=torch.uint8)
    got = ops.strip_pitch(surface, h, w, pitch)
    assert got.shape == (rows, w) and got.is_contiguous()
    assert got[1].tolist() == list(range(pitch, pitch + w))
    with pytest.raises(ValueError, match="pitch"):
        ops.strip_pitch(surface, h, w, 4)
    with pytest.raises(ValueError, match="elements"):
        ops.strip_pitch(surface[:10], h, w, pitch)


def test_validation_errors() -> None:
    spec = SPECS[0]
    with pytest.raises(TypeError, match="uint8"):
        ops.semiplanar_to_rgb(torch.zeros(6, 4, dtype=torch.int16), spec)
    with pytest.raises(ValueError, match="4:2:0"):
        ops.semiplanar_to_rgb(torch.zeros(5, 4, dtype=torch.uint8), spec)
    with pytest.raises(ValueError, match="even"):
        ops.rgb_to_semiplanar(torch.zeros(3, 3, 4), spec)
