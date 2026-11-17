"""Mains-power detection.

Benchmarks on a laptop are only meaningful on mains power, because the GPU is
power-capped on battery. This module answers one question without any
third-party dependency: is the machine plugged in?

Ownership: no GPU resources. Pure CPU, safe to call from any thread.
"""

from __future__ import annotations

import ctypes
import logging
import sys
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
