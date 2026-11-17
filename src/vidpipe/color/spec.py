"""Colour specification shared by every colour-conversion implementation.

A ``ColorSpec`` says how Y'CbCr code values map to R'G'B': which matrix
(BT.601 or BT.709), which range (limited/"TV" or full/"PC") and the bit depth.
All three implementations (NumPy reference, PyTorch ops, fused CUDA kernel)
derive their constants from ``ycbcr_to_rgb_affine`` / ``rgb_to_ycbcr_affine``
here, so they cannot disagree about a coefficient.

Conventions (identical in every implementation, see ADR 0006):

* RGB is planar ``(3, H, W)``, normalised to ``[0, 1]``, gamma-encoded (no
  transfer-function conversion is done; that is not part of matrix conversion).
* Chroma upsampling (4:2:0 to 4:4:4) is nearest-neighbour: each chroma sample
  covers its 2x2 block of luma samples.
* Chroma downsampling (4:4:4 to 4:2:0) is the mean of each 2x2 block.
* Quantisation is ``floor(x + 0.5)`` followed by a clip to the legal code
  range. Not ``rint``: round-half-to-even is awkward to reproduce in a kernel.

Device: none. This module is pure Python arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

# Luma coefficients (Kr, Kb) from ITU-R BT.601-7 and BT.709-6. Kg = 1 - Kr - Kb.
_LUMA_COEFFS: dict[str, tuple[float, float]] = {
    "bt601": (0.299, 0.114),
    "bt709": (0.2126, 0.0722),
}

# Height above which unspecified streams are assumed to be BT.709 (the usual
# "SD is 601, HD is 709" rule used by FFmpeg-based players and by broadcasters).
HD_MIN_HEIGHT = 720


class Matrix(StrEnum):
    """Y'CbCr matrix coefficients."""

    BT601 = "bt601"
    BT709 = "bt709"


class Range(StrEnum):
    """Quantisation range of the Y'CbCr code values."""

    LIMITED = "limited"  # 8-bit: Y 16..235, C 16..240
    FULL = "full"  # 8-bit: 0..255


@dataclass(frozen=True)
class ColorSpec:
    """Matrix, range and bit depth of a Y'CbCr signal."""

    matrix: Matrix = Matrix.BT709
    range: Range = Range.LIMITED
    bit_depth: int = 8

    def __post_init__(self) -> None:
        if self.bit_depth not in (8, 10):
            raise ValueError(
                f"bit_depth must be 8 or 10, got {self.bit_depth}. "
                "Only NV12 (8-bit) and P010 (10-bit) surfaces are supported."
            )

    @property
    def max_code(self) -> int:
        """Largest code value: 255 for 8-bit, 1023 for 10-bit."""
        return (1 << self.bit_depth) - 1

    @property
    def luma_coeffs(self) -> tuple[float, float, float]:
        """(Kr, Kg, Kb)."""
        kr, kb = _LUMA_COEFFS[self.matrix.value]
        return kr, 1.0 - kr - kb, kb

    @property
    def y_offset(self) -> float:
        """Code value of black."""
        return 0.0 if self.range is Range.FULL else float(16 << (self.bit_depth - 8))

    @property
    def y_scale(self) -> float:
        """Code values between black and white."""
        if self.range is Range.FULL:
            return float(self.max_code)
        return float(219 << (self.bit_depth - 8))

    @property
    def c_offset(self) -> float:
        """Code value of zero chroma."""
        return float(1 << (self.bit_depth - 1))

    @property
    def c_scale(self) -> float:
        """Code values spanned by chroma going from -0.5 to +0.5."""
        if self.range is Range.FULL:
            return float(self.max_code)
        return float(224 << (self.bit_depth - 8))

    @property
    def y_code_range(self) -> tuple[int, int]:
        """Legal (min, max) luma code values."""
        if self.range is Range.FULL:
            return 0, self.max_code
        s = self.bit_depth - 8
        return 16 << s, 235 << s

    @property
    def c_code_range(self) -> tuple[int, int]:
        """Legal (min, max) chroma code values."""
        if self.range is Range.FULL:
            return 0, self.max_code
        s = self.bit_depth - 8
        return 16 << s, 240 << s


Affine = tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float]]


def ycbcr_to_rgb_affine(spec: ColorSpec) -> Affine:
    """Return ``(M, bias)`` such that ``rgb = M @ [Y, Cb, Cr] + bias``.

    ``Y, Cb, Cr`` are integer code values (not normalised); ``rgb`` is
    normalised to ``[0, 1]`` before clipping. Folding the offsets and scales
    into one affine map is what lets the fused kernel do the conversion in a
    single multiply-add per channel.
    """
    kr, kg, kb = spec.luma_coeffs
    ys, cs = 1.0 / spec.y_scale, 1.0 / spec.c_scale
    r_cr = 2.0 * (1.0 - kr)
    b_cb = 2.0 * (1.0 - kb)
    g_cb = -kb * b_cb / kg
    g_cr = -kr * r_cr / kg
    m = (
        (ys, 0.0, r_cr * cs),
        (ys, g_cb * cs, g_cr * cs),
        (ys, b_cb * cs, 0.0),
    )
    yo, co = spec.y_offset, spec.c_offset
    bias = (
        -(m[0][0] * yo + m[0][1] * co + m[0][2] * co),
        -(m[1][0] * yo + m[1][1] * co + m[1][2] * co),
        -(m[2][0] * yo + m[2][1] * co + m[2][2] * co),
    )
    return m, bias


def rgb_to_ycbcr_affine(spec: ColorSpec) -> Affine:
    """Return ``(M, bias)`` such that ``[Y, Cb, Cr] = M @ rgb + bias``.

    ``rgb`` is normalised to ``[0, 1]``; the result is in code values, before
    rounding and clipping.
    """
    kr, kg, kb = spec.luma_coeffs
    ys, cs = spec.y_scale, spec.c_scale
    cb = 1.0 / (2.0 * (1.0 - kb))
    cr = 1.0 / (2.0 * (1.0 - kr))
    m = (
        (kr * ys, kg * ys, kb * ys),
        (-kr * cb * cs, -kg * cb * cs, (1.0 - kb) * cb * cs),
        ((1.0 - kr) * cr * cs, -kg * cr * cs, -kb * cr * cs),
    )
    return m, (spec.y_offset, spec.c_offset, spec.c_offset)


def resolve_color_spec(
    matrix: str | None,
    color_range: str | None,
    height: int,
    bit_depth: int = 8,
) -> tuple[ColorSpec, list[str]]:
    """Turn stream metadata into a ``ColorSpec``, applying the fallback rules.

    ``matrix`` and ``color_range`` are the stream's tags, or None / "unspecified"
    when the stream does not say. Returns the spec and a list of the assumptions
    made, so the caller can log them and record them in the results (no silent
    fallbacks).

    Rules (ADR 0006): an untagged matrix is BT.709 for ``height >= 720`` and
    BT.601 below; an untagged range is limited. A tagged but unsupported matrix
    (for example BT.2020) is an error, not a fallback.
    """
    assumptions: list[str] = []
    m = (matrix or "unspecified").lower()
    if m in ("bt709",):
        mat = Matrix.BT709
    elif m in ("bt601", "smpte170m", "bt470bg"):
        mat = Matrix.BT601
    elif m in ("unspecified", "unknown", "reserved"):
        mat = Matrix.BT709 if height >= HD_MIN_HEIGHT else Matrix.BT601
        assumptions.append(f"matrix untagged: assumed {mat.value} for height {height}")
    else:
        raise ValueError(
            f"unsupported colour matrix {matrix!r}. Supported: bt709, bt601 "
            "(smpte170m, bt470bg). Convert the clip to BT.709 first."
        )
    r = (color_range or "unspecified").lower()
    if r in ("limited", "tv", "mpeg"):
        rng = Range.LIMITED
    elif r in ("full", "pc", "jpeg"):
        rng = Range.FULL
    elif r in ("unspecified", "unknown"):
        rng = Range.LIMITED
        assumptions.append("range untagged: assumed limited")
    else:
        raise ValueError(f"unsupported colour range {color_range!r}. Supported: limited, full.")
    return ColorSpec(mat, rng, bit_depth), assumptions
