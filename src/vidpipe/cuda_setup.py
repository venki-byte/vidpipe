"""Process-level CUDA scheduling: spin-wait vs blocking synchronisation.

By default ``cudaDeviceSynchronize`` (and ``torch.cuda.synchronize`` / ``Stream.synchronize``)
*spin-waits*, so a thread waiting for the GPU keeps one CPU core at 100%. The sequential
pipelines wait on the GPU constantly, so they showed one saturated core while the GPU did the
work. ``cudaDeviceScheduleBlockingSync`` makes the waiting thread sleep instead.

Measured on this machine with a synchronised 2048x2048 matmul loop: cpu/wall = 1.00 with the
default and 0.04 with blocking sync, for about 4% longer wall time (microbenchmark, see
``docs/perf-log.md`` for the pipeline-level measurement).

The flag must be set *before* the CUDA context is created, so call ``enable_blocking_sync``
before the first CUDA call in the process. It is a no-op with a warning if CUDA is already
initialised. Verified on torch 2.14.1 / cudart 12.x on Windows by calling the torch-bundled
``cudart64_*.dll`` through ctypes.
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC = 4
ENV_VAR = "VIDPIPE_SYNC_MODE"  # "blocking" (default for the CLI) or "spin"
APPLIED_MODE = "spin"  # what this process actually runs with (CUDA default until changed)


def _cudart_path() -> Path | None:
    import torch

    lib = Path(torch.__file__).parent / "lib"
    for pattern in ("cudart64_*.dll", "libcudart*.so*"):
        found = sorted(lib.glob(pattern))
        if found:
            return found[0]
    return None


def enable_blocking_sync() -> bool:
    """Make CUDA synchronisation sleep instead of spin. Returns True if the flag was applied."""
    import torch

    if torch.cuda.is_initialized():
        log.warning("CUDA is already initialised; blocking sync cannot be enabled any more.")
        return False
    path = _cudart_path()
    if path is None:
        log.warning("could not find the torch-bundled cudart; keeping spin-wait sync.")
        return False
    status = ctypes.CDLL(str(path)).cudaSetDeviceFlags(CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC)
    if status != 0:
        log.warning("cudaSetDeviceFlags returned %d; keeping spin-wait sync.", status)
        return False
    log.debug("CUDA blocking synchronisation enabled")
    return True


def apply_sync_mode(default: str = "blocking") -> str:
    """Apply the sync mode from ``VIDPIPE_SYNC_MODE`` (or ``default``); return the mode used."""
    global APPLIED_MODE
    mode = os.environ.get(ENV_VAR, default).lower()
    if mode not in ("blocking", "spin"):
        raise ValueError(f"{ENV_VAR} must be 'blocking' or 'spin', got {mode!r}.")
    if mode == "blocking" and not enable_blocking_sync():
        mode = "spin"
    APPLIED_MODE = mode
    return mode
