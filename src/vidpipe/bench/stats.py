"""Statistics for benchmark results: percentiles, variation, bootstrap intervals.

The harness never reports a single best run. For each configuration it reports
the median across runs, the coefficient of variation, and a bootstrap 95%
confidence interval for the median. The bootstrap is used because run-to-run
FPS on a laptop is not normally distributed (thermal state gives it a tail) and
there are only a handful of runs.

Device: CPU. Inputs are sequences of floats; outputs are floats. The bootstrap
is seeded, so the same results file always produces the same interval.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 20261117

F64 = npt.NDArray[np.float64]


def _as_array(values: Sequence[float], what: str) -> F64:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{what} needs a non-empty 1-D sequence of numbers.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{what} got a non-finite value; a failed run must not be averaged in.")
    return arr


def median(values: Sequence[float]) -> float:
    """Median of ``values``."""
    return float(np.median(_as_array(values, "median")))


def percentile(values: Sequence[float], q: float) -> float:
    """The ``q``-th percentile (0..100) with linear interpolation between order statistics."""
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"percentile q must be within 0..100, got {q}.")
    return float(np.percentile(_as_array(values, "percentile"), q))


def coefficient_of_variation(values: Sequence[float]) -> float:
    """Sample standard deviation divided by the mean (0.0 for a single value)."""
    arr = _as_array(values, "coefficient_of_variation")
    if arr.size < 2:
        return 0.0
    mean = float(arr.mean())
    if mean == 0.0:
        raise ValueError("coefficient of variation is undefined for a mean of zero.")
    return float(arr.std(ddof=1) / abs(mean))


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[F64], F64] | None = None,
    confidence: float = 0.95,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval for a statistic (default: the median).

    ``statistic`` must accept a 2-D array ``(resamples, n)`` and reduce along
    axis 1. Returns ``(low, high)``. With a single value the interval collapses
    to that value; that is a statement of ignorance, and the caller should
    report the run count alongside it.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}.")
    if resamples < 1:
        raise ValueError(f"resamples must be positive, got {resamples}.")
    arr = _as_array(values, "bootstrap_ci")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    samples = arr[idx]
    stats = np.median(samples, axis=1) if statistic is None else statistic(samples)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(stats, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(low), float(high)


@dataclass(frozen=True)
class Summary:
    """Across-run summary of one metric for one configuration."""

    n: int
    median: float
    mean: float
    minimum: float
    maximum: float
    cv: float
    ci_low: float
    ci_high: float


def summarize(values: Sequence[float], seed: int = DEFAULT_SEED) -> Summary:
    """Median, mean, range, coefficient of variation and bootstrap 95% CI of the median."""
    arr = _as_array(values, "summarize")
    low, high = bootstrap_ci(values, seed=seed)
    return Summary(
        n=int(arr.size),
        median=float(np.median(arr)),
        mean=float(arr.mean()),
        minimum=float(arr.min()),
        maximum=float(arr.max()),
        cv=coefficient_of_variation(values),
        ci_low=low,
        ci_high=high,
    )


def frame_time_stats(completion_times: Sequence[float]) -> tuple[float, float, float]:
    """Per-run frame statistics from the times at which frames left the pipeline.

    Input: monotonically non-decreasing completion timestamps in seconds
    (``time.perf_counter``), one per measured frame, at least two.
    Output: ``(fps, frame_ms_p50, frame_ms_p95)`` where FPS is
    ``(n - 1) / (last - first)`` and the percentiles are over the ``n - 1``
    intervals between consecutive completions.
    """
    arr = _as_array(completion_times, "frame_time_stats")
    if arr.size < 2:
        raise ValueError("frame_time_stats needs at least two completion times.")
    deltas = np.diff(arr)
    if np.any(deltas < 0):
        raise ValueError("completion times must be non-decreasing.")
    span = float(arr[-1] - arr[0])
    fps = math.inf if span == 0.0 else (arr.size - 1) / span
    return fps, float(np.percentile(deltas, 50) * 1e3), float(np.percentile(deltas, 95) * 1e3)


def medians_agree(a: Sequence[float], b: Sequence[float]) -> tuple[bool, float, float]:
    """Do two sets of runs agree within their own measured variation?

    Returns ``(agree, relative_difference, tolerance)`` where the relative
    difference is ``|median(a) - median(b)| / mean of the two medians`` and the
    tolerance is the larger coefficient of variation of the two sets. This is
    the Phase 5 acceptance test "running it twice gives medians that agree
    within the measured coefficient of variation".
    """
    ma, mb = median(a), median(b)
    centre = (ma + mb) / 2.0
    if centre == 0.0:
        raise ValueError("cannot compare medians that are both zero.")
    rel = abs(ma - mb) / abs(centre)
    tol = max(coefficient_of_variation(a), coefficient_of_variation(b))
    return rel <= tol, rel, tol
