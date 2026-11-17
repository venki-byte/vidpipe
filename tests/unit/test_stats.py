"""Benchmark statistics on inputs with known answers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vidpipe.bench.stats import (
    bootstrap_ci,
    coefficient_of_variation,
    frame_time_stats,
    median,
    medians_agree,
    percentile,
    summarize,
)


def test_median_and_percentile() -> None:
    assert median([3.0, 1.0, 2.0]) == 2.0
    assert median([1.0, 2.0, 3.0, 4.0]) == 2.5
    values = list(map(float, range(1, 101)))  # 1..100
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 100.0
    assert percentile(values, 95) == pytest.approx(95.05)  # linear interpolation
    with pytest.raises(ValueError, match=r"0\.\.100"):
        percentile(values, 101)


def test_rejects_empty_and_non_finite() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        median([])
    with pytest.raises(ValueError, match="non-finite"):
        median([1.0, math.nan])
    with pytest.raises(ValueError, match="non-finite"):
        summarize([1.0, math.inf])


def test_coefficient_of_variation() -> None:
    # mean 10, sample std = sqrt(((-2)^2 + 0 + 2^2) / 2) = 2
    assert coefficient_of_variation([8.0, 10.0, 12.0]) == pytest.approx(0.2)
    assert coefficient_of_variation([5.0]) == 0.0
    assert coefficient_of_variation([7.0, 7.0, 7.0]) == 0.0
    with pytest.raises(ValueError, match="mean of zero"):
        coefficient_of_variation([-1.0, 1.0])


def test_bootstrap_ci_is_deterministic_and_brackets_the_median() -> None:
    values = [98.0, 100.0, 101.0, 102.0, 110.0]
    low, high = bootstrap_ci(values)
    assert (low, high) == bootstrap_ci(values)  # seeded
    assert min(values) <= low <= median(values) <= high <= max(values)
    assert bootstrap_ci(values, seed=1) == bootstrap_ci(values, seed=1)


def test_bootstrap_ci_degenerate_cases() -> None:
    assert bootstrap_ci([42.0]) == (42.0, 42.0)
    assert bootstrap_ci([5.0, 5.0, 5.0]) == (5.0, 5.0)
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_ci([1.0, 2.0], confidence=1.0)
    with pytest.raises(ValueError, match="resamples"):
        bootstrap_ci([1.0, 2.0], resamples=0)


def test_bootstrap_ci_narrows_with_more_data_and_covers_the_truth() -> None:
    rng = np.random.default_rng(0)
    small = rng.normal(100.0, 5.0, size=5).tolist()
    large = rng.normal(100.0, 5.0, size=200).tolist()
    w_small = np.subtract(*bootstrap_ci(small)[::-1])
    low, high = bootstrap_ci(large)
    assert (high - low) < w_small
    assert low < 100.0 < high


def test_bootstrap_ci_custom_statistic() -> None:
    low, high = bootstrap_ci([1.0, 2.0, 3.0, 4.0], statistic=lambda s: s.mean(axis=1))
    assert 1.0 <= low < 2.5 < high <= 4.0


def test_summarize() -> None:
    s = summarize([10.0, 12.0, 11.0, 13.0, 9.0])
    assert s.n == 5 and s.median == 11.0 and s.mean == 11.0
    assert (s.minimum, s.maximum) == (9.0, 13.0)
    assert s.ci_low <= s.median <= s.ci_high
    assert s.cv == pytest.approx(math.sqrt(2.5) / 11.0)


def test_frame_time_stats_uniform() -> None:
    times = [i / 50.0 for i in range(101)]  # exactly 50 fps
    fps, p50, p95 = frame_time_stats(times)
    assert fps == pytest.approx(50.0)
    assert p50 == pytest.approx(20.0)
    assert p95 == pytest.approx(20.0)


def test_frame_time_stats_sees_stalls_in_p95_not_p50() -> None:
    deltas = [0.010] * 90 + [0.100] * 10
    times = np.concatenate([[0.0], np.cumsum(deltas)]).tolist()
    fps, p50, p95 = frame_time_stats(times)
    assert p50 == pytest.approx(10.0)
    assert p95 == pytest.approx(100.0)
    assert fps == pytest.approx(100 / 1.9)


def test_frame_time_stats_validation() -> None:
    with pytest.raises(ValueError, match="at least two"):
        frame_time_stats([1.0])
    with pytest.raises(ValueError, match="non-decreasing"):
        frame_time_stats([0.0, 2.0, 1.0])
    assert frame_time_stats([1.0, 1.0])[0] == math.inf


def test_medians_agree() -> None:
    a = [100.0, 101.0, 99.0, 100.5, 99.5]
    b = [100.4, 100.9, 99.2, 100.1, 99.8]
    agree, rel, tol = medians_agree(a, b)
    assert agree and rel <= tol
    c = [120.0, 121.0, 119.0, 120.5, 119.5]
    agree, rel, tol = medians_agree(a, c)
    assert not agree and rel > tol
    with pytest.raises(ValueError, match="both zero"):
        medians_agree([0.0, 0.0], [0.0, 0.0])
