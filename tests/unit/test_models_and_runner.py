"""Config, models, weights and the Torch runner (CPU)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from vidpipe.config import (
    PRESETS,
    available_pipeline_ids,
    clip_filename,
    load_pipeline_config,
)
from vidpipe.models import build_model
from vidpipe.models.srvgg import GENERAL_X4V3, SRVGGNetCompact, seeded_random_srvgg
from vidpipe.models.weights import load_srvgg_weights, sha256_file, weights_spec
from vidpipe.runners.torch_runner import TorchRunner


def test_five_pipeline_configs_match_the_plan() -> None:
    assert available_pipeline_ids() == ["A", "B", "C", "D", "E"]
    a, b, c, d, e = (load_pipeline_config(i) for i in "ABCDE")
    assert (a.decode, a.precision, a.encode, a.execution) == ("cpu", "fp32", "cpu", "sequential")
    assert b.preprocess == "torch_u8_pinned" and b.precision == "fp16"
    assert (c.runner, c.decode, c.encode) == ("ort", "nvdec", "nvenc")
    assert d.runner == "trt" and d.execution == "sequential"
    assert e.execution == "overlapped"


def test_config_errors_and_filenames(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Available ids"):
        load_pipeline_config("Z")
    bad = tmp_path / "x.yaml"
    bad.write_text("id: X\nname: x\nbogus: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid pipeline config"):
        load_pipeline_config(bad)
    assert clip_filename("testsrc2", "p540", "h264") == "testsrc2_p540_h264.mp4"
    assert clip_filename("testsrc2", "p1080", "hevc", 10) == "testsrc2_p1080_hevc10.mp4"
    assert PRESETS["p540"] == (960, 540)
    with pytest.raises(ValueError, match="unknown preset"):
        clip_filename("a", "p999", "h264")


def test_srvgg_parameter_count_and_shape() -> None:
    model = SRVGGNetCompact(**GENERAL_X4V3)  # type: ignore[arg-type]
    assert sum(p.numel() for p in model.parameters()) == 1_213_296
    out = model.eval()(torch.zeros(1, 3, 8, 12))
    assert out.shape == (1, 3, 32, 48)


def test_seeded_weights_are_deterministic_and_finite() -> None:
    x = torch.linspace(0, 1, 3 * 16 * 16).reshape(1, 3, 16, 16)
    with torch.inference_mode():
        a, b = seeded_random_srvgg(0)(x), seeded_random_srvgg(0)(x)
        c = seeded_random_srvgg(1)(x)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert torch.isfinite(a).all() and a.abs().max() < 10


def test_build_model_identity_and_fallback_note() -> None:
    m, notes = build_model("identity")
    x = torch.rand(1, 3, 4, 4)
    assert torch.equal(m(x), x) and notes == []
    _, notes = build_model("srvgg_x4", weights_dir=Path("/nonexistent"))
    assert len(notes) == 1 and "seeded random" in notes[0]
    with pytest.raises(ValueError, match="unknown model"):
        build_model("nope")


def test_weights_checksum_checks(tmp_path: Path) -> None:
    f = tmp_path / "w.pth"
    torch.save({"params": {"a": torch.ones(2)}}, f)
    good = hashlib.sha256(f.read_bytes()).hexdigest()
    assert sha256_file(f) == good
    assert "a" in load_srvgg_weights(f, good)
    with pytest.raises(ValueError, match="expected"):
        load_srvgg_weights(f, "0" * 64)
    with pytest.raises(ValueError, match="no pinned"):
        load_srvgg_weights(f, "")
    with pytest.raises(FileNotFoundError, match="assets fetch"):
        load_srvgg_weights(tmp_path / "missing.pth", good)
    assert weights_spec(tmp_path / "none.toml").sha256 == ""


def test_torch_runner_identity_and_srvgg_cpu() -> None:
    runner = TorchRunner(build_model("identity")[0], "fp32", device="cpu")
    assert runner.upscale == 1
    runner.load(8, 8)
    x = torch.rand(1, 3, 8, 8)
    assert torch.equal(runner.infer(x), x)
    out = torch.empty_like(x)
    assert runner.infer(x, out=out) is out
    sr = TorchRunner(seeded_random_srvgg(), "fp32", device="cpu")
    assert sr.upscale == 4 and sr.infer(x).shape == (1, 3, 32, 32)
    with pytest.raises(TypeError, match="expects"):
        runner.infer(x.half())
    with pytest.raises(ValueError, match="N, 3, H, W"):
        runner.infer(torch.rand(3, 8, 8))
    with pytest.raises(ValueError, match="FP16 on CPU"):
        TorchRunner(build_model("identity")[0], "fp16", device="cpu")
    runner.close()
