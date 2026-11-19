"""Structural checks on a pipeline's output: frame count and timestamps.

A pipeline that drops the last few frames (a missing flush) or rewrites
timestamps is wrong even if every surviving frame looks perfect. These checks
catch that class of bug. Each returns a ``CheckOutcome`` rather than raising,
so a test or a benchmark can report every problem at once.

Device: CPU. Inputs are sequences of Python ints (presentation timestamps in
the stream's time base, or exact Fractions of seconds). Ownership: inputs are never modified.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class CheckOutcome:
    """Result of one structural check: ``ok`` and a message naming the first problem."""

    ok: bool
    message: str

    def __bool__(self) -> bool:
        return self.ok


def check_frame_count(expected: int, actual: int) -> CheckOutcome:
    """Frames out must equal frames in."""
    if expected == actual:
        return CheckOutcome(True, f"{actual} frames")
    hint = (
        "the tail is missing: a stage or the encoder was probably not flushed"
        if actual < expected
        else "extra frames: a stage emitted a frame more than once"
    )
    return CheckOutcome(False, f"expected {expected} frames, got {actual} ({hint})")


def check_timestamps_monotonic(pts: Sequence[int | Fraction]) -> CheckOutcome:
    """Presentation timestamps must be strictly increasing."""
    for i in range(1, len(pts)):
        if pts[i] <= pts[i - 1]:
            return CheckOutcome(
                False,
                f"timestamp at frame {i} ({pts[i]}) is not greater than the previous "
                f"({pts[i - 1]})",
            )
    return CheckOutcome(True, f"{len(pts)} timestamps strictly increasing")


def check_timestamps_equal(
    expected: Sequence[int | Fraction], actual: Sequence[int | Fraction]
) -> CheckOutcome:
    """Every output timestamp must equal the input timestamp of the same frame."""
    if len(expected) != len(actual):
        return CheckOutcome(
            False, f"timestamp count differs: expected {len(expected)}, got {len(actual)}"
        )
    for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
        if e != a:
            return CheckOutcome(False, f"timestamp differs at frame {i}: expected {e}, got {a}")
    return CheckOutcome(True, f"{len(actual)} timestamps identical")
