"""The checks behind ``vidpipe doctor``. Each one tests, never assumes.

The four functional checks demanded by PLAN.md Phase 0 really run the thing: an ONNX
Runtime session with its active provider asserted, a TensorRT engine build and run, one
NVDEC frame decoded and one NVENC frame encoded. A library that imports but cannot work
fails its row; nothing is assumed from an import succeeding.
"""

from __future__ import annotations

import platform
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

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
    import av.filter

    missing = [c for c in ("libx264", "libx265") if c not in av.codecs_available]
    if missing:
        raise RuntimeError(f"PyAV build lacks encoders: {missing}")
    if "testsrc2" not in av.filter.filters_available:
        raise RuntimeError("PyAV build lacks the testsrc2 filter")
    return f"PyAV {av.__version__} with libx264, libx265, testsrc2"


def check_ort_session() -> str:
    """Create an ONNX Runtime session on a tiny model and assert CUDAExecutionProvider is first."""
    import tempfile

    import torch

    from vidpipe.models.identity import Identity
    from vidpipe.runners.ort_runner import OrtRunner

    with tempfile.TemporaryDirectory() as tmp:
        runner = OrtRunner(Identity(), "fp16", onnx_dir=Path(tmp))
        runner.load(32, 32)  # raises if the CUDA provider is not active
        x = torch.rand(1, 3, 32, 32, device="cuda", dtype=torch.float16)
        ok = bool(torch.equal(runner.infer(x), x))
        providers = runner.providers()
        runner.close()
    if not ok:
        raise RuntimeError("ONNX Runtime identity model changed its input")
    return f"providers {providers}"


def check_trt_engine() -> str:
    """Build a trivial TensorRT engine (identity model, 32x32) and run it."""
    import tempfile

    import torch

    from vidpipe.models.identity import Identity
    from vidpipe.runners.trt_runner import TrtRunner

    with tempfile.TemporaryDirectory() as tmp:
        runner = TrtRunner(Identity(), "fp16", cache_dir=Path(tmp), workspace_mb=256)
        runner.load(32, 32)
        x = torch.rand(1, 3, 32, 32, device="cuda", dtype=torch.float16)
        ok = bool(torch.equal(runner.infer(x), x))
        build = runner.build_seconds
        runner.close()
    if not ok:
        raise RuntimeError("TensorRT identity engine changed its input")
    return f"engine built in {build:.1f} s and ran"


def _tiny_clip(path: Path) -> None:
    from fractions import Fraction

    import numpy as np

    from vidpipe.io.encode import CpuEncoder

    enc = CpuEncoder(path, 256, 144, Fraction(30), Fraction(1, 15360), codec="h264", crf=20)
    frame = np.full((144 * 3 // 2, 256), 128, dtype=np.uint8)
    for i in range(4):
        enc.encode(frame, i * 512)
    enc.close()


def check_nvdec() -> str:
    """Decode one frame on NVDEC and check it landed on the GPU with the right shape."""
    import tempfile

    from vidpipe.io.nvcodec import NvDecoder

    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "t.mp4"
        _tiny_clip(clip)
        dec = NvDecoder(clip)
        frame = next(iter(dec.frames()))
        dec.close()
    if not frame.data.is_cuda or tuple(frame.data.shape) != (144 * 3 // 2, 256):
        raise RuntimeError(f"unexpected NVDEC output {frame.data.device} {tuple(frame.data.shape)}")
    return f"decoded a {frame.data.shape[1]}x{frame.data.shape[0] * 2 // 3} frame on {frame.data.device}"


def check_nvenc() -> str:
    """Encode one frame on NVENC and read the file back."""
    import tempfile
    from fractions import Fraction

    import torch

    from vidpipe.io.decode import read_all_times
    from vidpipe.io.nvcodec import NvEncoder

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "e.mp4"
        enc = NvEncoder(out, 256, 144, Fraction(30), Fraction(1, 15360), codec="hevc")
        enc.encode(torch.full((144 * 3 // 2, 256), 128, dtype=torch.uint8, device="cuda"), 0)
        enc.close()
        n = len(read_all_times(out))
    if n != 1:
        raise RuntimeError(f"NVENC wrote {n} frames, expected 1")
    return "encoded 1 frame to HEVC on NVENC"


def package_check(dist: str, *alts: str) -> Callable[[], str]:
    """A check that a distribution is installed, reporting its version."""

    def run() -> str:
        v = package_version(dist, *alts)
        if v is None:
            raise RuntimeError(f"{dist} is not installed")
        return f"{dist} {v}"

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
        Check("onnxruntime session + providers", check_ort_session, "pip install 'onnxruntime-gpu[cuda,cudnn]'; see docs/versions.md"),
        Check("tensorrt engine build", check_trt_engine, "pip install tensorrt-cu12"),
        Check("nvdec decode one frame", check_nvdec, "pip install PyNvVideoCodec; update the driver"),
        Check("nvenc encode one frame", check_nvenc, "pip install PyNvVideoCodec; update the driver"),
    ]  # fmt: skip
