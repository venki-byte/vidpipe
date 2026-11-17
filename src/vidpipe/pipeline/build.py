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
    missing = []
    if cfg.decode != "cpu":
        missing.append("NVDEC decode (needs PyNvVideoCodec, not installed/verified)")
    if cfg.encode != "cpu":
        missing.append("NVENC encode (needs PyNvVideoCodec, not installed/verified)")
    if cfg.runner != "torch":
        missing.append(f"{cfg.runner} runner (needs onnxruntime-gpu / tensorrt, not installed)")
    if cfg.preprocess == "kernel_gpu":
        missing.append("fused CuPy kernel (needs cupy, not installed)")
    if missing:
        raise NotAvailableError(
            f"pipeline {cfg.id} ({cfg.name}) needs components that are not available: "
            + "; ".join(missing)
            + ". See pending.md. Variants A and B run without them."
        )


def build_pipeline(
    spec: JobSpec,
) -> tuple[Source, list[Stage], list[BufferPool[Any]], list[str], list[Callable[[], None]]]:
    """Build ``(source, stages, pools, fallbacks, closers)`` for ``spec``."""
    from vidpipe.io.decode import CpuDecoder
    from vidpipe.io.encode import CpuEncoder

    cfg = spec.pipeline
    _require_available(cfg)
    if not torch.cuda.is_available():
        raise NotAvailableError("CUDA is not available to PyTorch; run `vidpipe doctor`.")
    device = "cuda"
    decoder = CpuDecoder(spec.input_path)
    info = decoder.info
    color, assumptions = resolve_color_spec(
        info.color_matrix, info.color_range, info.height, info.bit_depth
    )
    model, fallbacks = build_model(spec.model, spec.weights_dir)
    fallbacks = [*fallbacks, *assumptions]
    runner = TorchRunner(model, cfg.precision, device, fallbacks)
    runner.load(info.height, info.width)
    out_h, out_w = info.height * runner.upscale, info.width * runner.upscale
    encoder = CpuEncoder(
        spec.output_path,
        out_w,
        out_h,
        info.fps,
        info.time_base,
        codec=cfg.output_codec,
        preset=cfg.encoder_preset,
        bit_depth=info.bit_depth,
        color_matrix=color.matrix.value,
        color_range=color.range.value,
    )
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
    to_nv12_mode = "numpy" if cfg.preprocess == "numpy_f32_pageable" else "torch_download"
    stages: list[Stage] = [
        ToRgbStage(cfg.preprocess, color, dtype, device, rgb_pool),
        InferStage(runner, infer_pool),
        ToNv12Stage(to_nv12_mode, color, device),
        EncodeStage(encoder),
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
