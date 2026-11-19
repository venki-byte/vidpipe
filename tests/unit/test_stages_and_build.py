"""Stages through the real executor with fake decoder/encoder; build error paths."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from vidpipe.color import reference as ref
from vidpipe.color.spec import ColorSpec
from vidpipe.config import load_pipeline_config
from vidpipe.io.decode import DecodedFrame, StreamInfo
from vidpipe.models import build_model
from vidpipe.pipeline.build import JobSpec, NotAvailableError, build_pipeline
from vidpipe.pipeline.executor import Executor
from vidpipe.pipeline.pool import BufferPool
from vidpipe.pipeline.stages import (
    DecodeSource,
    EncodeStage,
    InferStage,
    ToNv12Stage,
    ToRgbStage,
)
from vidpipe.runners.torch_runner import TorchRunner

SPEC = ColorSpec()
H, W, N = 18, 26, 6
TB = Fraction(1, 15360)


class FakeDecoder:
    info = StreamInfo(W, H, Fraction(30), TB, "h264", 8, N, "bt709", "limited")

    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        small = rng.random((N, 3, H // 2, W // 2), dtype=np.float32)
        # block-constant chroma so 4:2:0 round trips within 2 codes
        self.source = [
            ref.rgb_to_semiplanar(np.repeat(np.repeat(s, 2, 1), 2, 2), SPEC) for s in small
        ]
        self.closed = False

    def frames(self) -> Iterator[DecodedFrame]:
        for i, f in enumerate(self.source):
            yield DecodedFrame(i, i * 512 + 7, f)

    def close(self) -> None:
        self.closed = True


class FakeEncoder:
    def __init__(self) -> None:
        self.frames: list[tuple[int, np.ndarray]] = []
        self.closed = 0
        self.frames_written = 0

    def encode(self, nv12: Any, pts: int) -> None:
        self.frames.append((pts, nv12))
        self.frames_written += 1

    def close(self) -> None:
        self.closed += 1


def _run(mode: str, pool: bool = False, max_frames: int | None = None) -> tuple[Any, ...]:
    dec, enc = FakeDecoder(), FakeEncoder()
    runner = TorchRunner(build_model("identity")[0], "fp32", device="cpu")
    pools = (
        [
            BufferPool(lambda: torch.empty(1, 3, H, W), 3),
            BufferPool(lambda: torch.empty(1, 3, H, W), 3),
        ]
        if pool
        else [None, None]
    )
    stages = [
        ToRgbStage("numpy_f32_pageable", SPEC, torch.float32, "cpu", pools[0]),
        InferStage(runner, pools[1]),
        ToNv12Stage("numpy", SPEC, "cpu"),
        EncodeStage(enc),
    ]
    live = [p for p in pools if p is not None]
    stats = Executor(DecodeSource(dec, max_frames), stages, pools=live).run(mode)
    return dec, enc, stats, live


@pytest.mark.parametrize("mode", ["sequential", "overlapped"])
@pytest.mark.parametrize("pool", [False, True])
def test_variant_a_identity_preserves_frames_pts_and_pixels(mode: str, pool: bool) -> None:
    dec, enc, stats, pools = _run(mode, pool)
    assert stats.frames_out == N == enc.frames_written
    assert [p for p, _ in enc.frames] == [i * 512 + 7 for i in range(N)]  # pts untouched
    for (_, out), src in zip(enc.frames, dec.source, strict=True):
        assert out.dtype == np.uint8 and out.shape == src.shape
        assert np.abs(out.astype(int) - src.astype(int)).max() <= 2
    assert dec.closed and enc.closed >= 1
    assert all(p.in_use == 0 for p in pools)


def test_max_frames_limits_the_source() -> None:
    _, enc, stats, _ = _run("sequential", max_frames=3)
    assert stats.frames_out == 3 == len(enc.frames)


def test_torch_gpu_mode_rejects_numpy_frames() -> None:
    stage = ToRgbStage("torch_gpu", SPEC, torch.float32, "cpu")
    from vidpipe.pipeline.stage import Item

    with pytest.raises(TypeError, match="CUDA tensor"):
        stage.process(Item(0, 0, TB, np.zeros((27, 26), dtype=np.uint8)))


def test_mode_validation() -> None:
    with pytest.raises(ValueError, match="to_rgb mode"):
        ToRgbStage("nope", SPEC, torch.float32, "cpu")
    with pytest.raises(ValueError, match="to_nv12 mode"):
        ToNv12Stage("nope", SPEC, "cpu")


def test_unbuildable_configs_fail_loudly_not_silently(tmp_path: Path) -> None:
    cfg = load_pipeline_config("D").model_copy(update={"preprocess": "kernel_gpu"})
    spec = JobSpec(cfg, "identity", tmp_path / "in.mp4", tmp_path / "o.mp4")
    with pytest.raises(NotAvailableError, match="fused CuPy kernel"):
        build_pipeline(spec)
    bad = load_pipeline_config("D").model_copy(update={"preprocess": "numpy_f32_pageable"})
    with pytest.raises(NotAvailableError, match="cannot follow NVDEC"):
        build_pipeline(JobSpec(bad, "identity", tmp_path / "in.mp4", tmp_path / "o.mp4"))


@pytest.mark.parametrize("pid", ["C", "D", "E"])
def test_gpu_variants_name_the_missing_clip(pid: str, tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    spec = JobSpec(load_pipeline_config(pid), "identity", tmp_path / "in.mp4", tmp_path / "o.mp4")
    with pytest.raises(FileNotFoundError, match="vidpipe assets make"):
        build_pipeline(spec)


def test_missing_input_clip_names_the_fix(tmp_path: Path) -> None:
    pytest.importorskip("av")
    spec = JobSpec(load_pipeline_config("A"), "identity", tmp_path / "x.mp4", tmp_path / "o.mp4")
    with pytest.raises(FileNotFoundError, match="vidpipe assets make"):
        build_pipeline(spec)


@pytest.mark.gpu
def test_variant_b_stages_on_cuda() -> None:
    dec, enc = FakeDecoder(), FakeEncoder()
    runner = TorchRunner(build_model("identity")[0], "fp16", device="cuda")
    stages = [
        ToRgbStage("torch_u8_pinned", SPEC, torch.float16, "cuda"),
        InferStage(runner),
        ToNv12Stage("torch_download", SPEC, "cuda"),
        EncodeStage(enc),
    ]
    from vidpipe.obs.timers import SyncClock

    Executor(DecodeSource(dec), stages, clock=SyncClock()).run("sequential")
    assert len(enc.frames) == N
    for (_, out), src in zip(enc.frames, dec.source, strict=True):
        assert np.abs(out.astype(int) - src.astype(int)).max() <= 2
