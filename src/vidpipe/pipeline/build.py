"""Turn a ``PipelineConfig`` into stages and run it: ``build_pipeline`` and ``run_job``.

Variants A and B (CPU decode and encode, PyTorch on the GPU) are buildable now.
Anything needing NVDEC, NVENC, ONNX Runtime or TensorRT raises
``NotAvailableError`` naming the missing component: a loud failure, never a silent
substitution (CLAUDE.md rule 6). See pending.md for when those land.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from vidpipe.color.spec import resolve_color_spec
from vidpipe.config import PipelineConfig
from vidpipe.models import build_model
from vidpipe.obs.timers import SyncClock
from vidpipe.obs.tracer import Tracer
from vidpipe.pipeline.executor import Executor, RunStats
from vidpipe.pipeline.pool import BufferPool
from vidpipe.pipeline.stage import Source, Stage
from vidpipe.pipeline.stages import (
    DecodeSource,
    EncodeStage,
    InferStage,
    NotAvailableError,
    ToNv12Stage,
    ToRgbStage,
)
from vidpipe.runners.base import dtype_for
from vidpipe.runners.torch_runner import TorchRunner

log = logging.getLogger(__name__)

__all__ = ["JobResult", "JobSpec", "NotAvailableError", "build_pipeline", "run_job"]

POOL_EXTRA_BUFFERS = 2  # 1 being written + frames the consumer holds (ADR 0004)


@dataclass
class JobSpec:
    """One pipeline run: which variant, model, input and output."""

    pipeline: PipelineConfig
    model: str
    input_path: Path
    output_path: Path
    warmup_frames: int = 0
    max_frames: int | None = None
    trace_path: Path | None = None
    weights_dir: Path | None = None
    start_frame: int = 0


@dataclass
class JobResult:
    """What a run produced."""

    stats: RunStats
    fallbacks: list[str]
    frames_in: int | None
    torch_peak_mb: float | None
    output_path: Path
    notes: dict[str, Any] = field(default_factory=dict)


def _require_available(cfg: PipelineConfig) -> None:
    """Fail loudly if a configured component cannot be used (no silent substitution)."""
    missing = []
    if cfg.decode == "nvdec" and cfg.preprocess in ("numpy_f32_pageable", "torch_u8_pinned"):
        missing.append("preprocess mode that expects CPU frames cannot follow NVDEC")
    if missing:
        raise NotAvailableError(
            f"pipeline {cfg.id} ({cfg.name}) cannot be built: " + "; ".join(missing) + "."
        )


def _make_runner(cfg: PipelineConfig, model: Any, fallbacks: list[str], device: str) -> Any:
    """Construct the configured runner; its own errors (missing library, no CUDA provider) propagate."""
    if cfg.runner == "torch":
        return TorchRunner(model, cfg.precision, device, fallbacks)
    if cfg.runner == "ort":
        from vidpipe.runners.ort_runner import OrtRunner

        return OrtRunner(model, cfg.precision, fallbacks=fallbacks)
    from vidpipe.runners.trt_runner import TrtRunner

    return TrtRunner(model, cfg.precision, fallbacks=fallbacks)


def build_pipeline(
    spec: JobSpec,
) -> tuple[Source, list[Stage], list[BufferPool[Any]], list[str], list[Callable[[], None]]]:
    """Build ``(source, stages, pools, fallbacks, closers)`` for ``spec``."""
    from vidpipe.io.decode import CpuDecoder
    from vidpipe.io.encode import CpuEncoder

    cfg = spec.pipeline
    _require_available(cfg)
    if not spec.input_path.is_file():  # the user's mistake is reported before the environment's
        raise FileNotFoundError(
            f"input video {spec.input_path} not found. Generate the test clips with "
            "`vidpipe assets make`."
        )
    if not torch.cuda.is_available():
        raise NotAvailableError("CUDA is not available to PyTorch; run `vidpipe doctor`.")
    device = "cuda"
    gpu_io = cfg.decode == "nvdec"
    if gpu_io:
        from vidpipe.io.nvcodec import NvDecoder

        decoder: Any = NvDecoder(spec.input_path)
    else:
        decoder = CpuDecoder(spec.input_path)
    info = decoder.info
    color, assumptions = resolve_color_spec(
        info.color_matrix, info.color_range, info.height, info.bit_depth
    )
    model, fallbacks = build_model(spec.model, spec.weights_dir)
    fallbacks = [*fallbacks, *assumptions]
    runner = _make_runner(cfg, model, fallbacks, device)
    runner.load(info.height, info.width)
    out_h, out_w = info.height * runner.upscale, info.width * runner.upscale
    enc_args = dict(
        codec=cfg.output_codec,
        preset=cfg.encoder_preset,
        bit_depth=info.bit_depth,
        color_matrix=color.matrix.value,
        color_range=color.range.value,
    )
    if cfg.encode == "nvenc":
        from vidpipe.io.nvcodec import NvEncoder

        encoder: Any = NvEncoder(
            spec.output_path, out_w, out_h, info.fps, info.time_base, **enc_args
        )
    else:
        encoder = CpuEncoder(spec.output_path, out_w, out_h, info.fps, info.time_base, **enc_args)
    dtype = dtype_for(cfg.precision)
    rgb_pool = infer_pool = None
    pools: list[BufferPool[Any]] = []
    if cfg.execution == "overlapped":
        n = cfg.pool_size or cfg.queue_depth + POOL_EXTRA_BUFFERS
        rgb_pool = BufferPool(
            lambda: torch.empty(1, 3, info.height, info.width, dtype=dtype, device=device),
            n,
            "rgb",
        )
        infer_pool = BufferPool(
            lambda: torch.empty(1, 3, out_h, out_w, dtype=dtype, device=device), n, "infer"
        )
        pools = [rgb_pool, infer_pool]
    if cfg.encode == "nvenc":
        to_nv12_mode = "kernel_gpu" if cfg.preprocess == "kernel_gpu" else "torch_gpu"
    else:
        to_nv12_mode = "numpy" if cfg.preprocess == "numpy_f32_pageable" else "torch_download"
    stages: list[Stage] = [
        ToRgbStage(cfg.preprocess, color, dtype, device, rgb_pool),
        InferStage(runner, infer_pool),
        ToNv12Stage(to_nv12_mode, color, device),
        EncodeStage(encoder, gpu=cfg.encode == "nvenc"),
    ]
    source = DecodeSource(decoder, spec.max_frames, spec.start_frame)
    return source, stages, pools, fallbacks, []


def run_job(spec: JobSpec, cancel: threading.Event | None = None) -> JobResult:
    """Build and run one job; always closes every resource.

    Records ``torch.cuda.max_memory_allocated`` for the run (CLAUDE.md VRAM discipline).
    """
    source, stages, pools, fallbacks, closers = build_pipeline(spec)
    cfg = spec.pipeline
    tracer = Tracer() if spec.trace_path is not None else None
    ex = Executor(
        source,
        stages,
        clock=SyncClock() if cfg.execution == "sequential" else None,
        cancel=cancel,
        tracer=tracer,
        queue_depth=cfg.queue_depth,
        pools=pools,
    )
    torch.cuda.reset_peak_memory_stats()
    try:
        stats = ex.run(cfg.execution)
    finally:
        for close in closers:
            close()
        if tracer is not None and spec.trace_path is not None:
            tracer.save(spec.trace_path)
    peak = torch.cuda.max_memory_allocated() / 2**20
    frames_in = getattr(getattr(source, "decoder", None), "info", None)
    return JobResult(
        stats=stats,
        fallbacks=fallbacks,
        frames_in=getattr(frames_in, "frame_count", None),
        torch_peak_mb=peak,
        output_path=spec.output_path,
    )
