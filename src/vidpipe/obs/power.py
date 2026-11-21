"""Mains-power detection.

Benchmarks on a laptop are only meaningful on mains power, because the GPU is
power-capped on battery. This module answers one question without any
third-party dependency: is the machine plugged in?

Ownership: no GPU resources. Pure CPU, safe to call from any thread.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import sys
from collections.abc import Iterator
from pathlib import Path

log = logging.getLogger(__name__)

_LINUX_POWER_SUPPLY = Path("/sys/class/power_supply")


class _SystemPowerStatus(ctypes.Structure):
    """Mirror of the Win32 ``SYSTEM_POWER_STATUS`` structure."""

    _fields_ = (
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    )


def _windows_on_mains() -> bool | None:
    status = _SystemPowerStatus()
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
    if not kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    # ACLineStatus: 0 = offline (battery), 1 = online (mains), 255 = unknown.
    return {0: False, 1: True}.get(int(status.ACLineStatus))


def _linux_on_mains(root: Path = _LINUX_POWER_SUPPLY) -> bool | None:
    if not root.is_dir():
        return None
    saw_battery = False
    for supply in sorted(root.iterdir()):
        try:
            kind = (supply / "type").read_text(encoding="ascii").strip()
        except OSError:
            continue
        if kind == "Mains":
            try:
                return (supply / "online").read_text(encoding="ascii").strip() == "1"
            except OSError:
                continue
        if kind == "Battery":
            saw_battery = True
    # A machine with no battery at all (desktop, CI runner) is on mains by definition.
    return None if saw_battery else True


# SetThreadExecutionState flags (winbase.h).
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002


@contextlib.contextmanager
def keep_awake() -> Iterator[bool]:
    """Keep the machine (and display) awake for the duration of the block.

    A laptop that sleeps, or drops into its screen-off low-power state, in the middle of a
    benchmark run produces a meaningless measurement (observed: a run spanning an overnight
    sleep). On Windows this uses ``SetThreadExecutionState``, which needs no administrator
    rights and is undone when the block exits. Yields True if the request was applied; on
    other platforms it does nothing and yields False.
    """
    applied = False
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
        flags = _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED
        applied = bool(kernel32.SetThreadExecutionState(flags))
        if not applied:
            log.warning("could not stop the system from sleeping during the benchmark")
    try:
        yield applied
    finally:
        if applied:
            ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)  # type: ignore[attr-defined,unused-ignore]


def on_mains_power() -> bool | None:
    """Return True on mains power, False on battery, None if it cannot be determined.

    Inputs: none. Output: ``bool | None``. Device: CPU only.
    """
    try:
        if sys.platform == "win32":
            return _windows_on_mains()
        if sys.platform.startswith("linux"):
            return _linux_on_mains()
    except OSError as exc:  # pragma: no cover - depends on the host
        log.warning("could not read the power state: %s", exc)
    return None
