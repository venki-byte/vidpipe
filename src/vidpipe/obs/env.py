"""Capture the environment block of a results file.

Package versions are read with ``importlib.metadata`` so no GPU library is
imported. GPU name, VRAM and driver come from ``nvidia-smi``; if that is
unavailable the GPU fields say ``"unknown"`` / 0 rather than being guessed.
"""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata

from vidpipe.bench.schema import Environment
from vidpipe.obs.power import on_mains_power

SMI_TIMEOUT_S = 5.0


def package_version(*dist_names: str) -> str | None:
    """First installed version among ``dist_names``, or None if none is installed."""
    for name in dist_names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def query_gpu() -> tuple[str, int, str]:
    """Return ``(name, vram_mb, driver)`` from nvidia-smi, or unknowns."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=SMI_TIMEOUT_S,
        ).stdout.strip()
        name, mem, driver = [p.strip() for p in out.splitlines()[0].split(",")]
        return name, int(float(mem)), driver
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return "unknown", 0, "unknown"


def capture_environment() -> Environment:
    """Describe this machine and the installed library versions."""
    gpu, vram, driver = query_gpu()
    return Environment(
        os=f"{platform.system()} {platform.release()} ({platform.version()})",
        python=platform.python_version(),
        cpu=platform.processor() or None,
        gpu=gpu,
        vram_mb=vram,
        driver=driver,
        torch=package_version("torch"),
        onnxruntime=package_version("onnxruntime-gpu", "onnxruntime"),
        tensorrt=package_version("tensorrt-cu12", "tensorrt"),
        pynvvideocodec=package_version("PyNvVideoCodec"),
        cupy=package_version("cupy-cuda12x", "cupy"),
        av=package_version("av"),
        on_mains_power=on_mains_power(),
    )
