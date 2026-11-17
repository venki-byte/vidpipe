"""The checks behind ``vidpipe doctor``. Each one tests, never assumes.

Four checks demanded by PLAN.md Phase 0 cannot be written yet because the libraries
are not installed and their APIs must be verified first (CLAUDE.md): an ONNX Runtime
session with its active providers, a TensorRT engine build, one NVDEC frame and one
NVENC frame. They are registered as required rows that FAIL with an honest message, so
``vidpipe doctor`` reports NOT OK until they are implemented. No fake passes.
"""

from __future__ import annotations

import platform
import shutil
import sys
from collections.abc import Callable

from vidpipe.doctor.core import Check, CheckWarning
from vidpipe.obs.env import package_version, query_gpu
from vidpipe.obs.power import on_mains_power

VRAM_BUDGET_MB = 3277  # 3.2 GB planning budget (CLAUDE.md)
MIN_DRIVER = {"win32": "531.61", "linux": "530.41.03"}
MIN_PYTHON = (3, 11)
MAX_PYTHON = (3, 12)


def parse_version(text: str) -> tuple[int, ...]:
    """``"531.61"`` -> ``(531, 61)``. Raises ValueError for non-numeric parts."""
    return tuple(int(p) for p in text.strip().split("."))


def version_at_least(have: str, minimum: str) -> bool:
    """True if version string ``have`` >= ``minimum`` (numeric, component-wise)."""
    a, b = parse_version(have), parse_version(minimum)
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)) >= b + (0,) * (width - len(b))


def check_platform() -> str:
    """OS and Python version; Python must be 3.11 or 3.12."""
    py = sys.version_info[:2]
    if not MIN_PYTHON <= py <= MAX_PYTHON:
        raise RuntimeError(f"Python {py[0]}.{py[1]} is outside 3.11-3.12")
    return f"{platform.system()} {platform.release()}, Python {platform.python_version()}"


def check_gpu() -> str:
    """GPU name and VRAM from nvidia-smi."""
    name, vram, _ = query_gpu()
    if name == "unknown":
        raise RuntimeError("nvidia-smi did not return a GPU")
    return f"{name}, {vram} MB"


def check_driver() -> str:
    """Driver version against the video SDK minimum for this OS."""
    _, _, driver = query_gpu()
    minimum = MIN_DRIVER["win32" if sys.platform == "win32" else "linux"]
    if driver == "unknown":
        raise RuntimeError("driver version unknown (nvidia-smi unavailable)")
    if not version_at_least(driver, minimum):
        raise RuntimeError(f"driver {driver} is older than the minimum {minimum}")
    return f"driver {driver} (minimum {minimum})"


def check_torch_cuda() -> str:
    """Allocate a GPU tensor, compute on it, read it back, free it."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    x = torch.arange(1024, device="cuda", dtype=torch.float32)
    total = float((x * 2).sum().item())
    del x
    torch.cuda.empty_cache()
    if total != 2 * sum(range(1024)):
        raise RuntimeError(f"GPU arithmetic returned {total}")
    return f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}"


def check_vram_budget() -> str:
    """The planning budget must fit in the card."""
    _, vram, _ = query_gpu()
    if vram < VRAM_BUDGET_MB:
        raise RuntimeError(f"card has {vram} MB, below the {VRAM_BUDGET_MB} MB budget")
    return f"{vram} MB total, planning budget {VRAM_BUDGET_MB} MB"


def check_power() -> str:
    """Benchmarks need mains power."""
    state = on_mains_power()
    if state is None:
        raise CheckWarning("could not determine the power state")
    if not state:
        raise CheckWarning(
            "running on battery; the GPU is power-capped. Plug in before benchmarking"
        )
    return "on mains power"


def check_ffmpeg() -> str:
    """FFmpeg binary on PATH (optional)."""
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("ffmpeg not found on PATH")
    return path


def check_pyav() -> str:
    """PyAV with libx264, libx265 and the testsrc2 filter."""
    import av

    missing = [c for c in ("libx264", "libx265") if c not in av.codecs_available]
    if missing:
        raise RuntimeError(f"PyAV build lacks encoders: {missing}")
    if "testsrc2" not in av.filters_available:
        raise RuntimeError("PyAV build lacks the testsrc2 filter")
    return f"PyAV {av.__version__} with libx264, libx265, testsrc2"


def package_check(dist: str, *alts: str) -> Callable[[], str]:
    """A check that a distribution is installed, reporting its version."""

    def run() -> str:
        v = package_version(dist, *alts)
        if v is None:
            raise RuntimeError(f"{dist} is not installed")
        return f"{dist} {v}"

    return run


def not_implemented(what: str, library: str) -> Callable[[], str]:
    """A required check that fails honestly until its library is installed and verified."""

    def run() -> str:
        raise RuntimeError(
            f"not implemented yet: {what} needs {library} installed so its API can be "
            "verified first (see pending.md)"
        )

    return run


def default_checks() -> list[Check]:
    """The ordered list of doctor checks."""
    pip = "pip install -e '.[gpu]' (see pending.md)"
    return [
        Check("platform", check_platform, "use Python 3.11 or 3.12 in .venv"),
        Check("gpu", check_gpu, "install the NVIDIA driver; run nvidia-smi"),
        Check("driver", check_driver, "update the NVIDIA driver"),
        Check("torch cuda", check_torch_cuda, "pip install torch --index-url https://download.pytorch.org/whl/cu126"),
        Check("vram budget", check_vram_budget, "reduce resolution; the card is too small"),
        Check("mains power", check_power, "plug in the charger", required=False),
        Check("ffmpeg", check_ffmpeg, "optional: assets and muxing use PyAV instead", required=False),
        Check("pyav", check_pyav, "pip install av  (needed for variants A/B and assets)"),
        Check("pkg onnxruntime-gpu", package_check("onnxruntime-gpu"), pip + "; fallback: run variant C through TorchRunner and record it", required=False),
        Check("pkg tensorrt", package_check("tensorrt-cu12", "tensorrt"), pip + "; fallback: ONNX Runtime", required=False),
        Check("pkg PyNvVideoCodec", package_check("PyNvVideoCodec"), pip + "; fallback: PyAV hardware decode, then CPU", required=False),
        Check("pkg cupy", package_check("cupy-cuda12x", "cupy"), pip + "; fallback: PyTorch-op colour conversion", required=False),
        Check("pkg nvidia-ml-py", package_check("nvidia-ml-py"), "pip install nvidia-ml-py; fallback: nvidia-smi sampling", required=False),
        Check("onnxruntime session + providers", not_implemented("creating an ORT session", "onnxruntime-gpu"), pip),
        Check("tensorrt engine build", not_implemented("building a trivial engine", "tensorrt-cu12"), pip),
        Check("nvdec decode one frame", not_implemented("decoding a frame on NVDEC", "PyNvVideoCodec"), pip),
        Check("nvenc encode one frame", not_implemented("encoding a frame on NVENC", "PyNvVideoCodec"), pip),
    ]  # fmt: skip
