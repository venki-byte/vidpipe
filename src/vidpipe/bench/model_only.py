"""Model-only benchmark: the ceiling FPS of each runner with no I/O at all.

Phase 2 deliverable. For each runner (``torch``, ``ort``, ``trt``) the model runs on a
resident GPU tensor at one resolution; each iteration is bracketed by a full CUDA
synchronise, so the time is the true latency of one frame (batch 1). Runs are
interleaved across runners (torch, ort, trt, torch, ort, trt, ...) and written to a
results file in schema v1 with ``pipeline = "model:<runner>"``. FP16 PSNR against the
PyTorch FP32 output is recorded in ``quality``.

Peak VRAM: ``torch_peak_mb`` is ``torch.cuda.max_memory_allocated`` (torch allocator
only); ``vram_peak_mb`` is the NVML/nvidia-smi figure, which also covers ORT and
TensorRT memory.
"""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from vidpipe import cuda_setup
from vidpipe.bench.schema import (
    Quality,
    ResultsFile,
    RunResult,
    StageMs,
    git_commit,
    now_iso,
    write_results,
)
from vidpipe.bench.stats import frame_time_stats
from vidpipe.config import PRESETS
from vidpipe.models import build_model
from vidpipe.obs.nvml import throttle_names
from vidpipe.quality.metrics import psnr

log = logging.getLogger(__name__)

RUNNERS = ("torch", "ort", "trt")
WARMUP_ITERS = 30


def make_runner(name: str, model: torch.nn.Module, precision: str, fallbacks: list[str]) -> Any:
    """Construct a runner by name."""
    if name == "torch":
        from vidpipe.runners.torch_runner import TorchRunner

        return TorchRunner(model, precision, fallbacks=fallbacks)
    if name == "ort":
        from vidpipe.runners.ort_runner import OrtRunner

        return OrtRunner(model, precision, fallbacks=fallbacks)
    if name == "trt":
        from vidpipe.runners.trt_runner import TrtRunner

        return TrtRunner(model, precision, fallbacks=fallbacks)
    raise ValueError(f"unknown runner {name!r}. Use one of {RUNNERS}.")


def run_model_only(
    model_name: str,
    preset: str,
    precision: str,
    runners: tuple[str, ...],
    runs: int,
    iters: int,
    sampler_factory: Callable[[], Any],
    environment_fn: Callable[[], Any],
    out_dir: Path,
    cooldown_s: float = 15.0,
) -> Path:
    """Benchmark the runners and write one results file; return its path."""
    width, height = PRESETS[preset]
    dtype = torch.float16 if precision == "fp16" else torch.float32
    x = torch.rand(1, 3, height, width, device="cuda", dtype=dtype)
    ref_model, notes = build_model(model_name)
    ref = make_runner("torch", ref_model, "fp32", notes)
    ref.load(height, width)
    reference = ref.infer(x.float()).float().cpu().numpy()
    ref.close()
    del ref
    gc.collect()
    torch.cuda.empty_cache()

    results: list[RunResult] = []
    failures: list[dict[str, str]] = []
    for run_index in range(runs):
        for name in runners:
            if results or failures:
                time.sleep(cooldown_s)
            model, fallbacks = build_model(model_name)
            runner = make_runner(name, model, precision, fallbacks)
            sampler = sampler_factory()
            try:
                torch.cuda.reset_peak_memory_stats()
                sampler.start()
                runner.load(height, width)
                for _ in range(WARMUP_ITERS):
                    runner.infer(x)
                torch.cuda.synchronize()
                stamps = [time.perf_counter()]
                for _ in range(iters):
                    runner.infer(x)
                    torch.cuda.synchronize()
                    stamps.append(time.perf_counter())
                y = runner.infer(x)
                torch.cuda.synchronize()
                tel = sampler.stop()
                db = psnr(reference, y.float().cpu().numpy(), peak=1.0)
            except Exception as exc:
                sampler.stop()
                log.exception("model-only run failed: %s", name)
                failures.append(
                    {"config": name, "run": str(run_index), "error": f"{type(exc).__name__}: {exc}"}
                )
                continue
            finally:
                runner.close()
                del runner, model
                gc.collect()
                torch.cuda.empty_cache()
            fps, p50, p95 = frame_time_stats(stamps)
            log.info(
                "run %d %-5s %.1f fps (p50 %.1f ms) peak NVML %s MB, %s C",
                run_index,
                name,
                fps,
                p50,
                tel.mem_used_max_mb,
                tel.temp_c_max,
            )
            results.append(
                RunResult(
                    pipeline=f"model:{name}",
                    model=model_name,
                    precision=precision,  # type: ignore[arg-type]
                    preset=preset,
                    clip="none",
                    input_codec="none",
                    output_codec="none",
                    run_index=run_index,
                    frames=iters,
                    warmup_frames=WARMUP_ITERS,
                    fps=fps,
                    frame_ms_p50=p50,
                    frame_ms_p95=p95,
                    stage_ms=StageMs(infer=1000.0 / fps),
                    vram_peak_mb=tel.mem_used_max_mb,
                    torch_peak_mb=int(torch.cuda.max_memory_allocated() / 2**20),
                    power_w_mean=tel.power_w_mean,
                    temp_c_max=tel.temp_c_max,
                    gpu_util_mean=tel.gpu_util_mean,
                    throttled=tel.throttled,
                    fallbacks=list(fallbacks),
                    quality=Quality(psnr_vs_reference_db=None if db == float("inf") else db),
                    notes={
                        "mode": "model_only",
                        "sync_mode": cuda_setup.APPLIED_MODE,
                        "psnr_basis": "vs torch fp32, peak 1.0",
                        "throttle_reasons": throttle_names(tel.throttle_bits),
                    },
                )
            )
    file = ResultsFile(
        created=now_iso(),
        git_commit=git_commit(),
        command=f"vidpipe bench-model --model {model_name} --preset {preset} --precision {precision}",
        environment=environment_fn(),
        runs=results,
        failures=failures,
    )
    from datetime import UTC, datetime

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return write_results(
        file, out_dir / f"{stamp}-model-only-{model_name}-{preset}-{precision}.json"
    )
