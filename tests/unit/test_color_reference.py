"""NumPy reference colour conversion against a hand-checkable table of colours.

The expected code values for the primaries are the well-known ones from the
standards (for example BT.601 limited red is Y=81, Cb=90, Cr=240). The
"arbitrary" colour is worked out by hand in ``test_arbitrary_colour_by_hand``.
"""

from __future__ import annotations

import numpy as np
import pytest

from vidpipe.color.reference import (
    rgb_float_to_u8,
    rgb_to_semiplanar,
    semiplanar_to_rgb,
    split_planes,
)
from vidpipe.color.spec import (
    ColorSpec,
    Matrix,
    Range,
    resolve_color_spec,
    rgb_to_ycbcr_affine,
    ycbcr_to_rgb_affine,
)

BT601_L = ColorSpec(Matrix.BT601, Range.LIMITED)
BT709_L = ColorSpec(Matrix.BT709, Range.LIMITED)
BT601_F = ColorSpec(Matrix.BT601, Range.FULL)
BT709_F = ColorSpec(Matrix.BT709, Range.FULL)

# (spec, name, (R, G, B) 8-bit, (Y, Cb, Cr) 8-bit)
TABLE = [
    (BT601_L, "red", (255, 0, 0), (81, 90, 240)),
    (BT601_L, "green", (0, 255, 0), (145, 54, 34)),
    (BT601_L, "blue", (0, 0, 255), (41, 240, 110)),
    (BT601_L, "white", (255, 255, 255), (235, 128, 128)),
    (BT601_L, "black", (0, 0, 0), (16, 128, 128)),
    (BT709_L, "red", (255, 0, 0), (63, 102, 240)),
    (BT709_L, "green", (0, 255, 0), (173, 42, 26)),
    (BT709_L, "blue", (0, 0, 255), (32, 240, 118)),
    (BT709_L, "white", (255, 255, 255), (235, 128, 128)),
    (BT709_L, "black", (0, 0, 0), (16, 128, 128)),
    (BT709_L, "arbitrary", (200, 100, 50), (117, 96, 174)),
    (BT601_F, "red", (255, 0, 0), (76, 85, 255)),
    (BT601_F, "green", (0, 255, 0), (150, 44, 21)),
    (BT601_F, "blue", (0, 0, 255), (29, 255, 107)),
    (BT601_F, "white", (255, 255, 255), (255, 128, 128)),
    (BT601_F, "black", (0, 0, 0), (0, 128, 128)),
    (BT709_F, "red", (255, 0, 0), (54, 99, 255)),
    (BT709_F, "green", (0, 255, 0), (182, 30, 12)),
    (BT709_F, "blue", (0, 0, 255), (18, 255, 116)),
    (BT709_F, "white", (255, 255, 255), (255, 128, 128)),
    (BT709_F, "black", (0, 0, 0), (0, 128, 128)),
]
IDS = [f"{spec.matrix.value}-{spec.range.value}-{name}" for spec, name, _, _ in TABLE]


def _flat_rgb(rgb8: tuple[int, int, int], h: int = 4, w: int = 6) -> np.ndarray:
    out = np.empty((3, h, w), dtype=np.float32)
    for c in range(3):
        out[c] = rgb8[c] / 255.0
    return out


def _flat_nv12(ycc: tuple[int, int, int], h: int = 4, w: int = 6) -> np.ndarray:
    out = np.empty((h * 3 // 2, w), dtype=np.uint8)
    out[:h] = ycc[0]
    out[h:, 0::2] = ycc[1]
    out[h:, 1::2] = ycc[2]
    return out


@pytest.mark.parametrize(("spec", "name", "rgb8", "ycc"), TABLE, ids=IDS)
def test_rgb_to_nv12_table(
    spec: ColorSpec, name: str, rgb8: tuple[int, int, int], ycc: tuple[int, int, int]
) -> None:
    nv12 = rgb_to_semiplanar(_flat_rgb(rgb8), spec)
    np.testing.assert_array_equal(nv12, _flat_nv12(ycc))


@pytest.mark.parametrize(("spec", "name", "rgb8", "ycc"), TABLE, ids=IDS)
def test_nv12_to_rgb_table(
    spec: ColorSpec, name: str, rgb8: tuple[int, int, int], ycc: tuple[int, int, int]
) -> None:
    rgb = semiplanar_to_rgb(_flat_nv12(ycc), spec)
    assert rgb.shape == (3, 4, 6) and rgb.dtype == np.float32
    got = rgb_float_to_u8(rgb)
    # Y'CbCr codes are rounded, so the way back is exact only to within 2 levels.
    expected = np.asarray(rgb8, dtype=np.int16).reshape(3, 1, 1)
    assert np.abs(got.astype(np.int16) - expected).max() <= 2


def test_arbitrary_colour_by_hand() -> None:
    # BT.709 limited, RGB (200, 100, 50):
    r, g, b = 200 / 255, 100 / 255, 50 / 255
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b  # 0.46137
    cb = (b - y) / 1.8556  # 2 * (1 - 0.0722)
    cr = (r - y) / 1.5748  # 2 * (1 - 0.2126)
    assert round(16 + 219 * y) == 117
    assert round(128 + 224 * cb) == 96
    assert round(128 + 224 * cr) == 174


def test_affine_maps_are_inverses() -> None:
    for spec in (BT601_L, BT709_L, BT601_F, BT709_F, ColorSpec(Matrix.BT709, Range.LIMITED, 10)):
        fwd, fwd_bias = rgb_to_ycbcr_affine(spec)
        inv, inv_bias = ycbcr_to_rgb_affine(spec)
        f, i = np.asarray(fwd), np.asarray(inv)
        np.testing.assert_allclose(i @ f, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(i @ np.asarray(fwd_bias) + np.asarray(inv_bias), 0, atol=1e-12)


@pytest.mark.parametrize("spec", [BT601_L, BT709_L, BT601_F, BT709_F])
def test_grey_ramp_round_trip_is_exact_to_one_level(spec: ColorSpec) -> None:
    # Greys have zero chroma, so only luma rounding contributes.
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    rgb = np.broadcast_to(ramp, (3, 2, 256)).copy()
    back = semiplanar_to_rgb(rgb_to_semiplanar(rgb, spec), spec)
    assert np.abs(rgb_float_to_u8(back).astype(int) - rgb_float_to_u8(rgb).astype(int)).max() <= 1


def test_chroma_is_block_mean_and_upsampling_is_nearest() -> None:
    # One 2x2 block with two red and two blue pixels: chroma must be the mean.
    rgb = np.zeros((3, 2, 2), dtype=np.float32)
    rgb[0, 0, :] = 1.0  # top row red
    rgb[2, 1, :] = 1.0  # bottom row blue
    nv12 = rgb_to_semiplanar(rgb, BT601_L)
    y, uv = split_planes(nv12, BT601_L)
    np.testing.assert_array_equal(y, [[81, 81], [41, 41]])
    assert tuple(uv[0, 0]) == (165, 175)  # mean of (90, 240) and (240, 110)
    back = semiplanar_to_rgb(nv12, BT601_L)
    # Nearest upsampling: all four pixels share one chroma sample.
    for ch in range(3):
        assert back[ch, 0, 0] == back[ch, 0, 1]
        assert back[ch, 1, 0] == back[ch, 1, 1]


def test_out_of_range_rgb_is_clipped() -> None:
    rgb = np.full((3, 2, 2), 1.5, dtype=np.float32)
    np.testing.assert_array_equal(rgb_to_semiplanar(rgb, BT709_L)[:2], 235)
    rgb[:] = -0.5
    np.testing.assert_array_equal(rgb_to_semiplanar(rgb, BT709_L)[:2], 16)


def test_p010_round_trip() -> None:
    spec = ColorSpec(Matrix.BT709, Range.LIMITED, 10)
    white = rgb_to_semiplanar(_flat_rgb((255, 255, 255)), spec)
    assert white.dtype == np.uint16
    y, uv = split_planes(white, spec)
    np.testing.assert_array_equal(y, 940 << 6)  # 10-bit white, MSB-aligned
    np.testing.assert_array_equal(uv, 512 << 6)
    rng = np.random.default_rng(0)
    rgb = rng.random((3, 6, 10), dtype=np.float32)
    # Constant per 2x2 block so chroma subsampling is lossless.
    rgb = np.repeat(np.repeat(rgb[:, ::2, ::2], 2, axis=1), 2, axis=2)
    back = semiplanar_to_rgb(rgb_to_semiplanar(rgb, spec), spec)
    # 10-bit quantisation error is a quarter of the 8-bit one.
    assert np.abs(back - rgb).max() < 2.0 / 1023


def test_random_round_trip_within_two_levels_when_chroma_is_blockwise() -> None:
    rng = np.random.default_rng(1)
    small = rng.random((3, 9, 13), dtype=np.float32)
    rgb = np.repeat(np.repeat(small, 2, axis=1), 2, axis=2)  # 18 x 26, not a multiple of 16
    for spec in (BT601_L, BT709_L, BT601_F, BT709_F):
        back = semiplanar_to_rgb(rgb_to_semiplanar(rgb, spec), spec)
        diff = np.abs(rgb_float_to_u8(back).astype(int) - rgb_float_to_u8(rgb).astype(int))
        assert diff.max() <= 2, spec


def test_input_validation() -> None:
    with pytest.raises(TypeError, match="uint8"):
        semiplanar_to_rgb(np.zeros((6, 4), dtype=np.uint16), BT709_L)
    with pytest.raises(ValueError, match="4:2:0"):
        semiplanar_to_rgb(np.zeros((5, 4), dtype=np.uint8), BT709_L)
    with pytest.raises(ValueError, match="2-D"):
        semiplanar_to_rgb(np.zeros((3, 6, 4), dtype=np.uint8), BT709_L)
    with pytest.raises(ValueError, match="even dimensions"):
        rgb_to_semiplanar(np.zeros((3, 3, 4), dtype=np.float32), BT709_L)
    with pytest.raises(ValueError, match=r"\(3, H, W\)"):
        rgb_to_semiplanar(np.zeros((4, 4), dtype=np.float32), BT709_L)
    with pytest.raises(ValueError, match="bit_depth"):
        ColorSpec(bit_depth=12)


def test_resolve_color_spec_rules() -> None:
    spec, notes = resolve_color_spec("bt709", "tv", 1080)
    assert spec == BT709_L and notes == []
    spec, notes = resolve_color_spec(None, None, 1080)
    assert spec == BT709_L and len(notes) == 2
    spec, notes = resolve_color_spec("unspecified", "pc", 480)
    assert spec == BT601_F and len(notes) == 1
    spec, _ = resolve_color_spec("smpte170m", "limited", 1080, bit_depth=10)
    assert spec == ColorSpec(Matrix.BT601, Range.LIMITED, 10)
    with pytest.raises(ValueError, match="unsupported colour matrix"):
        resolve_color_spec("bt2020nc", "tv", 2160)
    with pytest.raises(ValueError, match="unsupported colour range"):
        resolve_color_spec("bt709", "weird", 1080)
