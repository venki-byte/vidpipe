"""Tests that need the NVIDIA GPU (skipped automatically without CUDA). Small workloads only."""

from __future__ import annotations

import time
from collections.abc import Iterable
from fractions import Fraction

import numpy as np
import pytest
import torch

from vidpipe.color import reference as ref
from vidpipe.color import torch_ops as ops
from vidpipe.color.spec import ColorSpec, Matrix, Range
from vidpipe.models import build_model
from vidpipe.obs.nvml import NvidiaSmiBackend, NvmlSampler
from vidpipe.obs.timers import CudaEventTimer, SyncClock
from vidpipe.pipeline.executor import Executor, WallClock
from vidpipe.pipeline.stage import Item, Source, Stage
from vidpipe.quality.metrics import psnr
from vidpipe.runners.torch_runner import TorchRunner

pytestmark = pytest.mark.gpu
SPECS = [ColorSpec(m, r) for m in (Matrix.BT601, Matrix.BT709) for r in (Range.LIMITED, Range.FULL)]


@pytest.mark.parametrize("spec", SPECS)
def test_color_on_cuda_matches_reference(spec: ColorSpec) -> None:
    rng = np.random.default_rng(3)
    rgb = rng.random((3, 66, 130), dtype=np.float32)
    nv12 = ref.rgb_to_semiplanar(rgb, spec)
    got_rgb = ops.semiplanar_to_rgb(torch.from_numpy(nv12).cuda(), spec, torch.float16)
    assert got_rgb.device.type == "cuda"
    assert np.abs(got_rgb.float().cpu().numpy() - ref.semiplanar_to_rgb(nv12, spec)).max() < 1e-3
    got_nv12 = ops.rgb_to_semiplanar(torch.from_numpy(rgb).cuda(), spec).cpu().numpy()
    assert np.abs(got_nv12.astype(int) - nv12.astype(int)).max() <= 1


def test_pitch_stripping_on_cuda() -> None:
    h, w, pitch = 16, 24, 32
    surface = torch.arange((h * 3 // 2) * pitch, dtype=torch.int32).remainder(251).to(torch.uint8)
    got = ops.strip_pitch(surface.cuda(), h, w, pitch)
    want = surface.reshape(-1, pitch)[:, :w]
    assert torch.equal(got.cpu(), want)


def test_fp16_vs_fp32_runner_psnr_is_high() -> None:
    model, _ = build_model("srvgg_x4")
    x32 = torch.rand(1, 3, 64, 64, device="cuda")
    y32 = TorchRunner(model, "fp32").infer(x32)
    y16 = TorchRunner(build_model("srvgg_x4")[0], "fp16").infer(x32.half())
    assert torch.isfinite(y16).all()
    db = psnr(y32.cpu().numpy(), y16.float().cpu().numpy(), peak=1.0)
    print(f"FP16 vs FP32 PSNR on seeded random weights: {db:.1f} dB")
    assert db > 40.0  # lenient floor; the measured value is printed, not asserted


def test_sync_clock_sees_gpu_work_that_wall_clock_misses() -> None:
    a = torch.rand(2048, 2048, device="cuda")
    a @ a  # warm-up: one-time cuBLAS initialisation must not count
    torch.cuda.synchronize()

    def work() -> None:
        for _ in range(20):
            a @ a  # asynchronous

    wall, sync = WallClock(), SyncClock()
    wall.start("s", True)
    work()
    t_wall = wall.stop("s", True)
    torch.cuda.synchronize()
    sync.start("s", True)
    work()
    t_sync = sync.stop("s", True)
    assert t_sync > t_wall  # submission time is shorter than execution time


def test_cuda_event_timer_positive() -> None:
    a = torch.rand(1024, 1024, device="cuda")
    timer = CudaEventTimer()
    timer.begin()
    a @ a
    timer.finish()
    assert timer.elapsed_ms() > 0.0


def test_nvidia_smi_backend_and_sampler_are_sane() -> None:
    s = NvidiaSmiBackend().sample()
    assert 0 <= s["gpu_util"] <= 100 and 0 < s["temp_c"] < 110 and s["power_w"] > 0
    sampler = NvmlSampler(interval_s=0.2)
    sampler.start()
    time.sleep(0.5)
    tel = sampler.stop()
    assert tel.samples >= 2 and tel.errors == [] and tel.throttled is not None


class _Src(Source):
    name = "src"

    def items(self) -> Iterable[Item]:
        g = torch.Generator().manual_seed(0)
        for i in range(12):
            yield Item(i, i, Fraction(1, 30), torch.rand(1, 3, 32, 32, generator=g).cuda())


class _Conv(Stage):
    uses_gpu = True
    group = "infer"

    def __init__(self, name: str) -> None:
        self.name = name
        self.w = torch.full((3, 3, 3, 3), 0.1, device="cuda")

    def process(self, item: Item) -> Iterable[Item]:
        return [item.derive(torch.nn.functional.conv2d(item.data, self.w, padding=1).tanh())]


class _Collect(Stage):
    name = "sink"
    group = "encode"
    uses_gpu = True

    def __init__(self) -> None:
        self.out: list[torch.Tensor] = []

    def process(self, item: Item) -> Iterable[Item]:
        self.out.append(item.data.clone())
        return [item]


def test_overlapped_with_cuda_streams_is_bit_exact_with_sequential() -> None:
    seq, ov = _Collect(), _Collect()
    Executor(_Src(), [_Conv("a"), _Conv("b"), seq], clock=SyncClock()).run("sequential")
    Executor(_Src(), [_Conv("a"), _Conv("b"), ov], queue_depth=2).run("overlapped")
    torch.cuda.synchronize()
    assert len(seq.out) == len(ov.out) == 12
    assert all(torch.equal(a, b) for a, b in zip(seq.out, ov.out, strict=True))
