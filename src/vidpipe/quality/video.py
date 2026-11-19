"""Compare two video files: frame count, timestamps, luma PSNR.

Used by the identity acceptance suite and as the harness's ``quality_fn``. Decodes with
the CPU decoder (PyAV), so it is independent of every GPU path under test. PSNR is on
the luma plane of NV12/P010 frames (code values; peak 255 or 1023), over every
``stride``-th frame to bound the cost.

Device: CPU. Inputs are paths; nothing is modified.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vidpipe.quality.checks import (
    CheckOutcome,
    check_frame_count,
    check_timestamps_equal,
    check_timestamps_monotonic,
)
from vidpipe.quality.metrics import psnr


@dataclass(frozen=True)
class VideoComparison:
    """Result of comparing an output video against a reference video."""

    frames_ref: int
    frames_out: int
    frame_count: CheckOutcome
    timestamps_equal: CheckOutcome
    timestamps_monotonic: CheckOutcome
    psnr_y_mean_db: float | None
    psnr_y_min_db: float | None
    frames_compared: int


def compare_videos(
    ref: Path, out: Path, stride: int = 10, max_frames: int | None = None
) -> VideoComparison:
    """Compare ``out`` against ``ref`` (same resolution expected).

    With ``max_frames`` only the first N frames of ``ref`` are the reference (for a job that
    was limited with ``--max-frames``).
    """
    from vidpipe.io.decode import CpuDecoder, read_all_times

    t_ref, t_out = read_all_times(ref), read_all_times(out)
    if max_frames is not None:
        t_ref = t_ref[:max_frames]
    count = check_frame_count(len(t_ref), len(t_out))
    ts_equal = check_timestamps_equal(t_ref, t_out)
    mono = check_timestamps_monotonic(t_out)
    dr, do = CpuDecoder(ref), CpuDecoder(out)
    values: list[float] = []
    try:
        peak = float((1 << dr.info.bit_depth) - 1) * (64.0 if dr.info.bit_depth == 10 else 1.0)
        for i, (a, b) in enumerate(zip(dr.frames(), do.frames(), strict=False)):
            if max_frames is not None and i >= max_frames:
                break
            if i % stride:
                continue
            h = a.data.shape[0] * 2 // 3
            if a.data.shape != b.data.shape:
                raise ValueError(
                    f"frame {i}: shapes differ {a.data.shape} vs {b.data.shape}; "
                    "PSNR needs equal resolution (use the identity model)."
                )
            values.append(psnr(a.data[:h], b.data[:h], peak=peak))
    finally:
        dr.close()
        do.close()
    finite = [v for v in values if np.isfinite(v)]
    return VideoComparison(
        frames_ref=len(t_ref),
        frames_out=len(t_out),
        frame_count=count,
        timestamps_equal=ts_equal,
        timestamps_monotonic=mono,
        psnr_y_mean_db=float(np.mean(finite)) if finite else None,
        psnr_y_min_db=float(np.min(finite)) if finite else None,
        frames_compared=len(values),
    )
