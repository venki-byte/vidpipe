"""Image quality metrics: PSNR and SSIM, as CPU NumPy reference implementations.

These exist to prove that an optimised path produces the same frames as the
reference path. They are not used to judge how good the model's output looks.

Device: CPU. Inputs are NumPy arrays of any real dtype; they are promoted to
float64 internally, so uint8 inputs cannot overflow. Ownership: inputs are
never modified; outputs are plain Python floats.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

ArrayLike = npt.NDArray[np.generic]
F64 = npt.NDArray[np.float64]

# SSIM constants from Wang, Bovik, Sheikh, Simoncelli (2004), "Image quality
# assessment: from error visibility to structural similarity".
SSIM_K1 = 0.01
SSIM_K2 = 0.03
SSIM_WINDOW = 11
SSIM_SIGMA = 1.5


def _check_same_shape(a: ArrayLike, b: ArrayLike) -> None:
    if a.shape != b.shape:
        raise ValueError(
            f"images must have the same shape, got {a.shape} and {b.shape}. "
            "Resize or crop one of them before comparing."
        )
    if a.size == 0:
        raise ValueError("images are empty; there is nothing to compare.")


def mse(a: ArrayLike, b: ArrayLike) -> float:
    """Mean squared error between two arrays of the same shape.

    Inputs: two arrays, any real dtype, any layout. Output: float. Device: CPU.
    """
    _check_same_shape(a, b)
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def psnr(a: ArrayLike, b: ArrayLike, peak: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB: ``10 * log10(peak**2 / mse)``.

    ``peak`` is the largest representable value (255 for 8-bit, 1023 for
    10-bit, 1.0 for normalised float). Returns ``math.inf`` for identical
    inputs. Device: CPU.
    """
    if peak <= 0:
        raise ValueError(f"peak must be positive, got {peak}.")
    err = mse(a, b)
    if err == 0.0:
        return math.inf
    return 10.0 * math.log10(peak * peak / err)


def gaussian_window(size: int = SSIM_WINDOW, sigma: float = SSIM_SIGMA) -> F64:
    """Return a normalised 1-D Gaussian window of odd length ``size``."""
    if size < 1 or size % 2 == 0:
        raise ValueError(f"window size must be a positive odd number, got {size}.")
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    w = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return np.asarray(w / w.sum(), dtype=np.float64)


def _filter_valid(img: F64, window: F64) -> F64:
    """Separable 2-D filter over the last two axes, 'valid' region only."""
    n = window.shape[0]
    h, w = img.shape[-2], img.shape[-1]
    rows = np.zeros((*img.shape[:-2], h - n + 1, w), dtype=np.float64)
    for i in range(n):
        rows += window[i] * img[..., i : i + h - n + 1, :]
    out = np.zeros((*img.shape[:-2], h - n + 1, w - n + 1), dtype=np.float64)
    for i in range(n):
        out += window[i] * rows[..., :, i : i + w - n + 1]
    return out


def ssim(
    a: ArrayLike,
    b: ArrayLike,
    peak: float = 255.0,
    window_size: int = SSIM_WINDOW,
    sigma: float = SSIM_SIGMA,
) -> float:
    """Mean structural similarity over the last two axes (height, width).

    Uses the standard Gaussian-weighted formulation with a ``window_size``
    window, evaluated only where the window fits entirely inside the image
    ('valid' mode), as in the original reference implementation. Leading axes
    (for example a channel axis in planar ``(C, H, W)`` layout) are treated as
    independent images and averaged.

    Returns a float in ``[-1, 1]``; 1.0 means identical. Device: CPU.
    """
    _check_same_shape(a, b)
    if a.ndim < 2:
        raise ValueError(f"ssim needs at least 2 dimensions (H, W), got shape {a.shape}.")
    if min(a.shape[-2], a.shape[-1]) < window_size:
        raise ValueError(
            f"image {a.shape[-2]}x{a.shape[-1]} is smaller than the {window_size}-pixel SSIM "
            "window. Use a smaller window_size or a larger image."
        )
    if peak <= 0:
        raise ValueError(f"peak must be positive, got {peak}.")
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    win = gaussian_window(window_size, sigma)
    c1 = (SSIM_K1 * peak) ** 2
    c2 = (SSIM_K2 * peak) ** 2

    mu_x = _filter_valid(x, win)
    mu_y = _filter_valid(y, win)
    var_x = _filter_valid(x * x, win) - mu_x * mu_x
    var_y = _filter_valid(y * y, win) - mu_y * mu_y
    cov = _filter_valid(x * y, win) - mu_x * mu_y

    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    return float(np.mean(numerator / denominator))
