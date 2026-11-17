"""PSNR, SSIM and structural checks on synthetic arrays with known answers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vidpipe.quality.checks import (
    check_frame_count,
    check_timestamps_equal,
    check_timestamps_monotonic,
)
from vidpipe.quality.metrics import SSIM_K1, gaussian_window, mse, psnr, ssim


def test_mse_known_value() -> None:
    a = np.zeros((4, 4), dtype=np.uint8)
    b = np.full((4, 4), 3, dtype=np.uint8)
    assert mse(a, b) == 9.0


def test_mse_uint8_does_not_wrap() -> None:
    # 0 - 255 would wrap to 1 in uint8 arithmetic.
    a = np.zeros((2, 2), dtype=np.uint8)
    b = np.full((2, 2), 255, dtype=np.uint8)
    assert mse(a, b) == 255.0**2


def test_psnr_identical_is_infinite() -> None:
    a = np.arange(64, dtype=np.uint8).reshape(8, 8)
    assert psnr(a, a.copy()) == math.inf


@pytest.mark.parametrize("delta", [1, 2, 5, 16])
def test_psnr_constant_offset(delta: int) -> None:
    # A constant offset d gives MSE = d^2, so PSNR = 20 * log10(255 / d).
    a = np.full((16, 16), 100, dtype=np.uint8)
    b = a + delta
    assert psnr(a, b) == pytest.approx(20.0 * math.log10(255.0 / delta), abs=1e-12)


def test_psnr_peak_scales() -> None:
    a = np.zeros((8, 8), dtype=np.float32)
    b = np.full((8, 8), 0.1, dtype=np.float32)
    assert psnr(a, b, peak=1.0) == pytest.approx(20.0, abs=1e-5)


def test_metrics_reject_shape_mismatch_and_empty() -> None:
    with pytest.raises(ValueError, match="same shape"):
        mse(np.zeros((2, 2)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="empty"):
        mse(np.zeros((0, 2)), np.zeros((0, 2)))
    with pytest.raises(ValueError, match="peak"):
        psnr(np.zeros((2, 2)), np.ones((2, 2)), peak=0.0)


def test_gaussian_window_is_normalised_and_symmetric() -> None:
    w = gaussian_window()
    assert w.shape == (11,)
    assert w.sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(w, w[::-1], rtol=0, atol=1e-18)
    assert int(np.argmax(w)) == 5
    with pytest.raises(ValueError, match="odd"):
        gaussian_window(10)


def test_ssim_identical_is_one() -> None:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, size=(40, 48), dtype=np.uint8)
    assert ssim(a, a.copy()) == pytest.approx(1.0, abs=1e-12)


def test_ssim_constant_images_closed_form() -> None:
    # Two flat images have zero variance and covariance, so SSIM reduces to the
    # luminance term (2*mx*my + C1) / (mx^2 + my^2 + C1).
    mx, my = 100.0, 120.0
    a = np.full((32, 32), mx)
    b = np.full((32, 32), my)
    c1 = (SSIM_K1 * 255.0) ** 2
    expected = (2 * mx * my + c1) / (mx * mx + my * my + c1)
    assert ssim(a, b) == pytest.approx(expected, abs=1e-9)


def test_ssim_inverted_image_is_negative() -> None:
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, size=(32, 32)).astype(np.float64)
    assert ssim(a, 255.0 - a) < 0.0


def test_ssim_orders_degradations() -> None:
    rng = np.random.default_rng(2)
    a = rng.integers(0, 256, size=(64, 64)).astype(np.float64)
    light = a + rng.normal(0, 2, a.shape)
    heavy = a + rng.normal(0, 40, a.shape)
    assert 1.0 > ssim(a, light) > ssim(a, heavy)


def test_ssim_planar_layout_averages_channels() -> None:
    rng = np.random.default_rng(3)
    a = rng.integers(0, 256, size=(3, 32, 32)).astype(np.float64)
    b = a.copy()
    b[0] = 255.0 - b[0]
    per_channel = [ssim(a[c], b[c]) for c in range(3)]
    assert ssim(a, b) == pytest.approx(float(np.mean(per_channel)), abs=1e-12)


def test_ssim_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="smaller than"):
        ssim(np.zeros((8, 8)), np.zeros((8, 8)))
    with pytest.raises(ValueError, match="at least 2"):
        ssim(np.zeros(32), np.zeros(32))
    with pytest.raises(ValueError, match="peak"):
        ssim(np.zeros((16, 16)), np.zeros((16, 16)), peak=-1.0)


def test_frame_count() -> None:
    assert check_frame_count(600, 600)
    short = check_frame_count(600, 598)
    assert not short and "flush" in short.message
    extra = check_frame_count(600, 601)
    assert not extra and "more than once" in extra.message


def test_timestamps_monotonic() -> None:
    assert check_timestamps_monotonic([0, 512, 1024])
    assert check_timestamps_monotonic([])
    repeated = check_timestamps_monotonic([0, 512, 512])
    assert not repeated and "frame 2" in repeated.message
    assert not check_timestamps_monotonic([0, 1024, 512])


def test_timestamps_equal() -> None:
    assert check_timestamps_equal([0, 1, 2], [0, 1, 2])
    differs = check_timestamps_equal([0, 1, 2], [0, 1, 3])
    assert not differs and "frame 2" in differs.message
    assert not check_timestamps_equal([0, 1, 2], [0, 1])
