"""All runners agree on the same GPU tensor (FP32 tolerance, FP16 PSNR). Real weights, small shape."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("tensorrt")

from vidpipe.models import build_model
from vidpipe.quality.metrics import psnr
from vidpipe.runners.ort_runner import OrtRunner
from vidpipe.runners.torch_runner import TorchRunner
from vidpipe.runners.trt_runner import TrtRunner, engine_cache_key

pytestmark = pytest.mark.gpu
H, W = 72, 96
FP32_ATOL = 5e-3  # measured max error TensorRT FP32 vs torch: 2.5e-3 (TF32 tensor cores on Ampere)
FP16_MIN_PSNR_DB = 45.0  # vs the FP32 PyTorch result, peak 1.0


def _input(dtype: torch.dtype) -> torch.Tensor:
    g = torch.Generator().manual_seed(7)
    return torch.rand(1, 3, H, W, generator=g).cuda().to(dtype)


@pytest.fixture(scope="module")
def reference() -> torch.Tensor:
    model, _ = build_model("srvgg_x4")
    return TorchRunner(model, "fp32").infer(_input(torch.float32))


def _runners(tmp: Path, precision: str) -> dict[str, object]:
    model, _ = build_model("srvgg_x4")
    return {
        "torch": TorchRunner(build_model("srvgg_x4")[0], precision),
        "ort": OrtRunner(model, precision, onnx_dir=tmp / "models"),
        "trt": TrtRunner(build_model("srvgg_x4")[0], precision, cache_dir=tmp),
    }


@pytest.mark.parametrize("name", ["torch", "ort", "trt"])
def test_fp32_runners_agree_with_torch_fp32(
    name: str, reference: torch.Tensor, tmp_path: Path
) -> None:
    r = _runners(tmp_path, "fp32")[name]
    r.load(H, W)  # type: ignore[attr-defined]
    y = r.infer(_input(torch.float32))  # type: ignore[attr-defined]
    torch.cuda.synchronize()
    assert y.shape == reference.shape and y.dtype == torch.float32
    assert float((y - reference).abs().max()) < FP32_ATOL


@pytest.mark.parametrize("name", ["torch", "ort", "trt"])
def test_fp16_runners_meet_psnr_and_are_finite(
    name: str, reference: torch.Tensor, tmp_path: Path
) -> None:
    r = _runners(tmp_path, "fp16")[name]
    r.load(H, W)  # type: ignore[attr-defined]
    y = r.infer(_input(torch.float16))  # type: ignore[attr-defined]
    torch.cuda.synchronize()
    assert y.dtype == torch.float16 and torch.isfinite(y).all()
    db = psnr(reference.cpu().numpy(), y.float().cpu().numpy(), peak=1.0)
    assert db > FP16_MIN_PSNR_DB, f"{name} fp16 PSNR {db:.1f} dB"


def test_ort_asserts_cuda_provider_and_binds_out_buffer(tmp_path: Path) -> None:
    model, _ = build_model("srvgg_x4")
    r = OrtRunner(model, "fp16", onnx_dir=tmp_path)
    r.load(H, W)
    assert r.providers()[0] == "CUDAExecutionProvider"
    out = torch.empty(1, 3, H * 4, W * 4, dtype=torch.float16, device="cuda")
    assert r.infer(_input(torch.float16), out=out) is out
    with pytest.raises(ValueError, match="out must be"):
        r.infer(_input(torch.float16), out=out[:, :, :8])


def test_trt_cache_hit_second_time_and_layer_report(tmp_path: Path) -> None:
    model, _ = build_model("srvgg_x4")
    first = TrtRunner(model, "fp16", cache_dir=tmp_path)
    first.load(H, W)
    assert first.cache_hit is False and first.build_seconds is not None
    assert first.engine_path is not None and first.engine_path.is_file()
    assert first.layer_report_path is not None and first.layer_report_path.stat().st_size > 100
    second = TrtRunner(build_model("srvgg_x4")[0], "fp16", cache_dir=tmp_path)
    second.load(H, W)
    assert second.cache_hit is True and second.engine_path == first.engine_path


def test_trt_dynamic_shapes_within_profile(tmp_path: Path) -> None:
    r = TrtRunner(build_model("srvgg_x4")[0], "fp16", cache_dir=tmp_path)
    r.load(H, W)
    small = torch.rand(1, 3, H // 2, W // 2, device="cuda", dtype=torch.float16)
    assert r.infer(small).shape == (1, 3, H * 2, W * 2)  # (H/2 * 4, W/2 * 4)


def test_cache_key_changes_with_every_component() -> None:
    base = (b"onnx", "GPU", (8, 6), "11.5", "fp16", ((1, 3, 2, 2),) * 3, 1024)
    k = engine_cache_key(*base)  # type: ignore[arg-type]
    for i, alt in enumerate([b"other", "GPU2", (8, 9), "11.6", "fp32", ((1, 3, 4, 4),) * 3, 512]):
        changed = list(base)
        changed[i] = alt
        assert engine_cache_key(*changed) != k, i  # type: ignore[arg-type]


def test_ort_numpy_path_matches_io_binding(tmp_path: Path) -> None:
    x = _input(torch.float16)
    bound = OrtRunner(build_model("srvgg_x4")[0], "fp16", onnx_dir=tmp_path)
    bound.load(H, W)
    plain = OrtRunner(build_model("srvgg_x4")[0], "fp16", onnx_dir=tmp_path, io_binding=False)
    plain.load(H, W)
    assert float((bound.infer(x) - plain.infer(x)).abs().max()) < 1e-3


def test_ort_tensorrt_provider_is_active_and_agrees(
    reference: torch.Tensor, tmp_path: Path
) -> None:
    r = OrtRunner(
        build_model("srvgg_x4")[0], "fp16", onnx_dir=tmp_path / "models", provider="tensorrt"
    )
    try:
        r.load(H, W)
    except RuntimeError as exc:
        # ORT 1.32's TensorRT EP is built for TensorRT 10 (nvinfer_10.dll); this environment has
        # TensorRT 11.5. Recorded in docs/blockers.md. The runner must fail loudly, not fall back.
        assert "did not activate TensorrtExecutionProvider" in str(exc)
        pytest.skip("ORT TensorRT EP needs TensorRT 10 libraries (see docs/blockers.md)")
    assert r.providers()[0] == "TensorrtExecutionProvider"
    y = r.infer(_input(torch.float16))
    assert psnr(reference.cpu().numpy(), y.float().cpu().numpy(), peak=1.0) > FP16_MIN_PSNR_DB


def test_ort_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="provider must be"):
        OrtRunner(build_model("identity")[0], "fp16", provider="coreml")
