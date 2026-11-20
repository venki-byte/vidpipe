"""Measure this GPU's practical ceilings and place the model and the colour kernels on a roofline.

Writes ``results/roofline/<UTC timestamp>-roofline.json``. Every ceiling here is *measured* on
this machine, not taken from a datasheet:

* memory bandwidth: device-to-device copy of a 256 MiB buffer (bytes read + bytes written);
* FP16 and FP32 math throughput: large square matmuls (2*n^3 FLOPs);
* colour conversion: the fused CuPy kernels and the Torch-op version at 1080p, timed with CUDA
  events; bytes moved are the minimum the conversion must read and write;
* model: FLOPs per frame of SRVGGNetCompact computed from its layer shapes, bytes per frame as
  the minimum activation traffic (each conv reads its input and writes its output once, FP16),
  latency taken from the newest model-only results file (TensorRT FP16, p540).

Run from the repository root with the GPU otherwise idle: ``python scripts/roofline.py``.
"""

from __future__ import annotations

import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vidpipe.bench.schema import git_commit, read_results  # noqa: E402
from vidpipe.color import kernels, torch_ops  # noqa: E402
from vidpipe.color.spec import ColorSpec  # noqa: E402
from vidpipe.config import PRESETS  # noqa: E402
from vidpipe.models.srvgg import GENERAL_X4V3  # noqa: E402

REPEATS = 30


def time_ms(fn, repeats: int = REPEATS) -> float:  # type: ignore[no-untyped-def]
    """Median GPU time of ``fn`` in ms, measured with CUDA events after a warm-up."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def measure_bandwidth_gbs() -> float:
    n = 256 * 2**20
    src = torch.empty(n, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    ms = time_ms(lambda: dst.copy_(src))
    return 2 * n / (ms / 1e3) / 1e9  # read + write


def measure_matmul_tflops(dtype: torch.dtype, n: int = 4096) -> float:
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    ms = time_ms(lambda: a @ b, repeats=10)
    return 2 * n**3 / (ms / 1e3) / 1e12


def model_flops_and_bytes(height: int, width: int) -> tuple[float, float]:
    """FLOPs and minimum activation bytes (FP16) per frame for SRVGGNetCompact x4."""
    feat, nconv, up = GENERAL_X4V3["num_feat"], GENERAL_X4V3["num_conv"], GENERAL_X4V3["upscale"]
    layers = [(3, feat)] + [(feat, feat)] * nconv + [(feat, 3 * up * up)]
    pixels = height * width
    flops = sum(2 * 9 * cin * cout * pixels for cin, cout in layers)
    bytes_ = sum((cin + cout) * 2 * pixels for cin, cout in layers)
    return float(flops), float(bytes_)


def colour_kernels(height: int, width: int) -> dict[str, dict[str, float]]:
    spec = ColorSpec()
    nv12 = torch.randint(16, 235, (height * 3 // 2, width), dtype=torch.uint8, device="cuda")
    rgb = torch.rand(3, height, width, device="cuda", dtype=torch.float16)
    out_rgb = torch.empty_like(rgb)
    out_nv12 = torch.empty_like(nv12)
    # Minimum traffic: read 1.5 B/px NV12, write 3 x 2 B/px FP16 RGB (and the reverse).
    to_rgb_bytes = height * width * (1.5 + 6.0)
    to_nv12_bytes = height * width * (6.0 + 1.5)
    out: dict[str, dict[str, float]] = {}
    for name, impl in (("torch_ops", torch_ops), ("fused_kernel", kernels)):
        a = time_ms(
            lambda impl=impl: impl.semiplanar_to_rgb(nv12, spec, torch.float16, out=out_rgb)
        )
        b = time_ms(lambda impl=impl: impl.rgb_to_semiplanar(rgb, spec, out=out_nv12))
        out[name] = {
            "to_rgb_ms": a,
            "to_nv12_ms": b,
            "to_rgb_gbs": to_rgb_bytes / (a / 1e3) / 1e9,
            "to_nv12_gbs": to_nv12_bytes / (b / 1e3) / 1e9,
        }
    return out


def model_latency_ms() -> tuple[float | None, str | None]:
    files = sorted((REPO / "results").glob("*-model-only-srvgg_x4-p540-fp16.json"))
    if not files:
        return None, None
    res = read_results(files[-1])
    trt = [r.frame_ms_p50 for r in res.runs if r.pipeline == "model:trt"]
    return (statistics.median(trt), files[-1].name) if trt else (None, files[-1].name)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False  # FP32 means FP32 for the FP32 ceiling
    bw = measure_bandwidth_gbs()
    fp16 = measure_matmul_tflops(torch.float16)
    fp32 = measure_matmul_tflops(torch.float32)
    width, height = PRESETS["p540"]
    flops, bytes_ = model_flops_and_bytes(height, width)
    latency, source = model_latency_ms()
    w1080, h1080 = PRESETS["p1080"]
    colour = colour_kernels(h1080, w1080)
    report = {
        "kind": "roofline",
        "created": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "git_commit": git_commit(REPO),
        "gpu": torch.cuda.get_device_name(0),
        "measured_ceilings": {
            "dram_bandwidth_gbs": bw,
            "fp16_matmul_tflops": fp16,
            "fp32_matmul_tflops": fp32,
            "ridge_point_fp16_flop_per_byte": fp16 * 1e12 / (bw * 1e9),
        },
        "model_p540_fp16": {
            "gflops_per_frame": flops / 1e9,
            "min_activation_mb_per_frame": bytes_ / 1e6,
            "arithmetic_intensity_flop_per_byte": flops / bytes_,
            "trt_latency_ms_p50": latency,
            "latency_source": source,
            "achieved_tflops": (flops / (latency / 1e3) / 1e12) if latency else None,
        },
        "colour_1080p": colour,
        "colour_arithmetic_intensity_flop_per_byte": 21.0
        / 7.5,  # ~21 FLOPs per pixel per direction
    }
    out = REPO / "results" / "roofline"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"{stamp}-roofline.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
