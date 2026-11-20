"""TensorRT builds and runs engines from the Q/DQ INT8 models written by ``vidpipe int8``."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytest.importorskip("tensorrt")

from vidpipe.config import artifacts_dir
from vidpipe.models import build_model
from vidpipe.quality.metrics import psnr
from vidpipe.runners.torch_runner import TorchRunner
from vidpipe.runners.trt_runner import TrtRunner

pytestmark = pytest.mark.gpu
H, W = 72, 96


@pytest.mark.parametrize("name", ["int8_full", "int8_mixed"])
def test_trt_runs_qdq_int8_model(name: str, tmp_path: Path) -> None:
    onnx = artifacts_dir() / "int8" / f"{name}.onnx"
    if not onnx.is_file():
        pytest.skip("run `vidpipe int8` first")
    model, _ = build_model("srvgg_x4")
    g = torch.Generator().manual_seed(3)
    x = torch.rand(1, 3, H, W, generator=g).cuda()  # seeded: uniform noise is a worst case
    ref = TorchRunner(model, "fp32").infer(x)
    r = TrtRunner(
        build_model("srvgg_x4")[0], "fp32", cache_dir=tmp_path, onnx_path=onnx, label=name
    )
    r.load(H, W)
    y = r.infer(x)
    torch.cuda.synchronize()
    assert y.shape == ref.shape and torch.isfinite(y).all()
    db = psnr(ref.cpu().numpy(), y.cpu().numpy(), peak=1.0)
    assert db > 25.0, (
        f"{name} PSNR {db:.1f} dB"
    )  # loose floor; the study reports the measured value
