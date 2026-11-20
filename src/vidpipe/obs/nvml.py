"""GPU telemetry sampler: utilisation, memory, power, temperature, codec engines.

``NvmlSampler`` polls a backend on a background thread and summarises the run in
a ``Telemetry``. Backends:

* ``NvidiaSmiBackend``: shells out to ``nvidia-smi`` (verified on this machine,
  needs nothing installed). Each call costs a process spawn, so its default
  interval is coarser.
* ``PynvmlBackend``: nvidia-ml-py. NOT TESTED until nvidia-ml-py is installed;
  written from the stable NVML API (nvmlInit, nvmlDeviceGetUtilizationRates, ...).

Throttling: ``clocks_throttle_reasons.active`` is a bitmask. A run is flagged
throttled if any power-cap or thermal-slowdown bit was set in any sample. Idle
(0x1) and application-clock (0x2) bits are not throttling.
"""

from __future__ import annotations

import functools
import logging
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger(__name__)

# Throttle-reason bits that mean the GPU slowed itself down.
THROTTLE_SW_POWER_CAP = 0x4
THROTTLE_HW_SLOWDOWN = 0x8
THROTTLE_SW_THERMAL = 0x20
THROTTLE_HW_THERMAL = 0x40
THROTTLE_HW_POWER_BRAKE = 0x80
THROTTLE_MASK = (
    THROTTLE_SW_POWER_CAP
    | THROTTLE_HW_SLOWDOWN
    | THROTTLE_SW_THERMAL
    | THROTTLE_HW_THERMAL
    | THROTTLE_HW_POWER_BRAKE
)

SMI_FIELDS = (
    "utilization.gpu",
    "memory.used",
    "power.draw",
    "temperature.gpu",
    "utilization.encoder",
    "utilization.decoder",
    "clocks_throttle_reasons.active",
)
SMI_TIMEOUT_S = 5.0
SERIES_KEYS = ("gpu_util", "mem_used_mb", "power_w", "temp_c", "enc_util", "dec_util")


class NvmlBackend(Protocol):
    """Source of one telemetry sample."""

    def sample(self) -> dict[str, float]:
        """Return keys ``SERIES_KEYS`` plus ``throttle_mask``."""

    def close(self) -> None:
        """Release resources."""


def parse_smi_line(line: str) -> dict[str, float]:
    """Parse one ``--format=csv,noheader,nounits`` row of ``SMI_FIELDS``."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != len(SMI_FIELDS):
        raise ValueError(f"expected {len(SMI_FIELDS)} fields from nvidia-smi, got {line!r}.")

    def num(text: str) -> float:
        return float(int(text, 16)) if text.lower().startswith("0x") else float(text)

    v = [num(p) for p in parts]
    return {
        "gpu_util": v[0],
        "mem_used_mb": v[1],
        "power_w": v[2],
        "temp_c": v[3],
        "enc_util": v[4],
        "dec_util": v[5],
        "throttle_mask": v[6],
    }


class NvidiaSmiBackend:
    """Samples through ``nvidia-smi`` (index 0)."""

    def sample(self) -> dict[str, float]:
        """Run nvidia-smi once and parse the result."""
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(SMI_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=SMI_TIMEOUT_S,
        ).stdout.strip()
        return parse_smi_line(out.splitlines()[0])

    def close(self) -> None:
        """Nothing to release."""


class PynvmlBackend:
    """Samples through nvidia-ml-py. Untested until that package is installed."""

    def __init__(self, index: int = 0) -> None:
        import pynvml

        self._n = pynvml
        pynvml.nvmlInit()
        self._h = pynvml.nvmlDeviceGetHandleByIndex(index)

    def sample(self) -> dict[str, float]:
        """Query NVML once."""
        n, h = self._n, self._h
        util = n.nvmlDeviceGetUtilizationRates(h)
        return {
            "gpu_util": float(util.gpu),
            "mem_used_mb": n.nvmlDeviceGetMemoryInfo(h).used / 2**20,
            "power_w": n.nvmlDeviceGetPowerUsage(h) / 1000.0,
            "temp_c": float(n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)),
            "enc_util": float(n.nvmlDeviceGetEncoderUtilization(h)[0]),
            "dec_util": float(n.nvmlDeviceGetDecoderUtilization(h)[0]),
            "throttle_mask": float(n.nvmlDeviceGetCurrentClocksThrottleReasons(h)),
        }

    def close(self) -> None:
        """Shut NVML down."""
        self._n.nvmlShutdown()


@dataclass
class Telemetry:
    """Summary of a sampled interval. ``None`` means no sample was taken."""

    samples: int = 0
    power_w_mean: float | None = None
    temp_c_max: int | None = None
    gpu_util_mean: float | None = None
    dec_util_mean: float | None = None
    enc_util_mean: float | None = None
    mem_used_max_mb: int | None = None
    throttled: bool | None = None
    throttle_bits: int = 0
    series: dict[str, list[float]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


THROTTLE_NAMES = {
    THROTTLE_SW_POWER_CAP: "sw_power_cap",
    THROTTLE_HW_SLOWDOWN: "hw_slowdown",
    THROTTLE_SW_THERMAL: "sw_thermal",
    THROTTLE_HW_THERMAL: "hw_thermal",
    THROTTLE_HW_POWER_BRAKE: "hw_power_brake",
}


def throttle_names(bits: int) -> str:
    """Comma-separated names of the throttle-reason bits set in ``bits`` (empty if none)."""
    return ",".join(name for bit, name in THROTTLE_NAMES.items() if bits & bit)


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def summarize_series(series: dict[str, list[float]], masks: list[float]) -> Telemetry:
    """Build a ``Telemetry`` from raw series and throttle masks."""
    n = len(series.get("power_w", []))
    if n == 0:
        return Telemetry()
    return Telemetry(
        samples=n,
        power_w_mean=_mean(series["power_w"]),
        temp_c_max=int(max(series["temp_c"])),
        gpu_util_mean=_mean(series["gpu_util"]),
        dec_util_mean=_mean(series["dec_util"]),
        enc_util_mean=_mean(series["enc_util"]),
        mem_used_max_mb=int(max(series["mem_used_mb"])),
        throttled=any(int(m) & THROTTLE_MASK for m in masks),
        throttle_bits=functools.reduce(lambda a, m: a | (int(m) & THROTTLE_MASK), masks, 0),
        series=series,
    )


IDLE_UTIL_MAX_PCT = 10.0  # GPU utilisation regarded as idle
IDLE_SETTLE_SAMPLES = 3  # consecutive idle samples required
IDLE_POLL_S = 1.0
IDLE_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class IdleState:
    """GPU state just before a run: whether it became idle, and what was in use."""

    idle: bool
    gpu_util: float
    mem_used_mb: float
    waited_s: float


def wait_for_idle(
    backend: NvmlBackend | None = None,
    util_max: float = IDLE_UTIL_MAX_PCT,
    settle: int = IDLE_SETTLE_SAMPLES,
    poll_s: float = IDLE_POLL_S,
    timeout_s: float = IDLE_TIMEOUT_S,
    sleep: Any = time.sleep,
) -> IdleState:
    """Wait until GPU utilisation stays at or below ``util_max`` for ``settle`` samples.

    Other applications (a browser, the desktop compositor) share a laptop GPU. A run that
    starts while they are busy measures them as well, so the harness waits for an idle GPU
    and records what it saw; if the GPU never settles within ``timeout_s`` the run goes ahead
    and the returned state says it was not idle.
    """
    backend = backend if backend is not None else NvidiaSmiBackend()
    waited, streak = 0.0, 0
    sample = backend.sample()
    while True:
        streak = streak + 1 if sample["gpu_util"] <= util_max else 0
        if streak >= settle:
            return IdleState(True, sample["gpu_util"], sample["mem_used_mb"], waited)
        if waited >= timeout_s:
            return IdleState(False, sample["gpu_util"], sample["mem_used_mb"], waited)
        sleep(poll_s)
        waited += poll_s
        sample = backend.sample()


class NvmlSampler:
    """Background sampler. ``start()`` then ``stop()`` returns the ``Telemetry``."""

    def __init__(self, interval_s: float = 0.5, backend: NvmlBackend | None = None) -> None:
        self.interval_s = interval_s
        self._backend = backend if backend is not None else NvidiaSmiBackend()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._series: dict[str, list[float]] = {k: [] for k in SERIES_KEYS}
        self._masks: list[float] = []
        self._errors: list[str] = []

    def _take(self) -> None:
        try:
            s = self._backend.sample()
        except Exception as exc:  # recorded in the result, never silently dropped
            self._errors.append(f"{type(exc).__name__}: {exc}")
            return
        for k in SERIES_KEYS:
            self._series[k].append(s[k])
        self._masks.append(s.get("throttle_mask", 0.0))

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self._take()
            self._stop.wait(max(0.0, self.interval_s - (time.perf_counter() - t0)))

    def start(self) -> None:
        """Start sampling on a daemon thread."""
        self._thread = threading.Thread(target=self._loop, name="nvml-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> Telemetry:
        """Stop, take one final sample, join the thread and summarise."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._take()
        self._backend.close()
        telemetry = summarize_series(self._series, self._masks)
        telemetry.errors = list(self._errors)
        if self._errors:
            log.warning("telemetry had %d sampling errors: %s", len(self._errors), self._errors[0])
        return telemetry
