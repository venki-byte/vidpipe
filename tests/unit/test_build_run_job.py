"""build_pipeline / run_job end to end with fake codecs (needs the GPU), model hash, CLI paths."""

from __future__ import annotations

import hashlib
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from vidpipe import cli
from vidpipe.color import reference as ref
from vidpipe.color.spec import ColorSpec
from vidpipe.config import load_pipeline_config
from vidpipe.io.decode import DecodedFrame, StreamInfo
from vidpipe.models.srvgg import seeded_random_srvgg
from vidpipe.pipeline.build import JobSpec, build_pipeline, run_job

SPEC = ColorSpec()
H, W, N = 18, 26, 8
TB = Fraction(1, 15360)
runner = CliRunner()


class FakeDecoder:
    def __init__(self, path: Path) -> None:
        self.info = StreamInfo(W, H, Fraction(30), TB, "h264", 8, N, "bt709", "limited")
        rng = np.random.default_rng(0)
        small = rng.random((N, 3, H // 2, W // 2), dtype=np.float32)
        self.source = [
            ref.rgb_to_semiplanar(np.repeat(np.repeat(s, 2, 1), 2, 2), SPEC) for s in small
        ]

    def frames(self) -> Any:
        for i, f in enumerate(self.source):
            yield DecodedFrame(i, i * 512, f)

    def close(self) -> None:
        pass


class FakeEncoder:
    instances: ClassVar[list[FakeEncoder]] = []

    def __init__(self, path: Path, width: int, height: int, *args: Any, **kwargs: Any) -> None:
        self.size, self.frames, self.closed = (width, height), [], 0
        self.kwargs = kwargs
        FakeEncoder.instances.append(self)

    def encode(self, nv12: Any, pts: int) -> None:
        self.frames.append((pts, nv12))

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    import vidpipe.io.decode as d
    import vidpipe.io.encode as e

    FakeEncoder.instances = []
    monkeypatch.setattr(d, "CpuDecoder", FakeDecoder)
    monkeypatch.setattr(e, "CpuEncoder", FakeEncoder)


def _spec(pid: str, model: str, tmp: Path, **kw: Any) -> JobSpec:
    source = tmp / "in.mp4"
    source.write_bytes(
        b""
    )  # placeholder: the fake decoder never reads it, the builder checks it exists
    return JobSpec(load_pipeline_config(pid), model, source, tmp / "out.mp4", **kw)


@pytest.mark.gpu
@pytest.mark.parametrize("pid", ["A", "B"])
def test_run_job_identity_variants_a_and_b(pid: str, fakes: None, tmp_path: Path) -> None:
    res = run_job(_spec(pid, "identity", tmp_path))
    enc = FakeEncoder.instances[-1]
    assert res.stats.frames_out == N == len(enc.frames) and enc.closed >= 1
    assert [p for p, _ in enc.frames] == [i * 512 for i in range(N)]
    assert enc.size == (W, H) and res.torch_peak_mb is not None and res.frames_in == N
    assert enc.kwargs["color_matrix"] == "bt709" and res.fallbacks == []


@pytest.mark.gpu
def test_run_job_srvgg_upscales_and_records_the_weights_fallback(
    fakes: None, tmp_path: Path
) -> None:
    res = run_job(
        _spec("B", "srvgg_x4", tmp_path, max_frames=3, weights_dir=tmp_path / "no-weights")
    )
    enc = FakeEncoder.instances[-1]
    assert enc.size == (W * 4, H * 4) and len(enc.frames) == 3
    assert enc.frames[0][1].shape == (H * 4 * 3 // 2, W * 4)
    assert any("seeded random" in f for f in res.fallbacks)  # no silent fallback


@pytest.mark.gpu
def test_start_frame_and_max_frames_select_a_range(fakes: None, tmp_path: Path) -> None:
    run_job(_spec("A", "identity", tmp_path, start_frame=3, max_frames=4))
    assert [p for p, _ in FakeEncoder.instances[-1].frames] == [3 * 512, 4 * 512, 5 * 512, 6 * 512]


@pytest.mark.gpu
def test_trace_file_is_written(fakes: None, tmp_path: Path) -> None:
    run_job(_spec("A", "identity", tmp_path, trace_path=tmp_path / "t.json", max_frames=2))
    assert (tmp_path / "t.json").stat().st_size > 0


def test_build_pipeline_returns_the_expected_stages(fakes: None, tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    source, stages, pools, fallbacks, _ = build_pipeline(_spec("B", "identity", tmp_path))
    assert [s.name for s in stages] == ["to_rgb", "infer", "to_nv12", "encode"]
    assert pools == [] and fallbacks == [] and source.name == "decode"


def test_seeded_srvgg_output_hash_is_stable() -> None:
    """Regression guard: seeded weights must keep producing the same output on CPU FP32."""
    model = seeded_random_srvgg(0)
    x = torch.linspace(0, 1, 3 * 8 * 8).reshape(1, 3, 8, 8)
    with torch.inference_mode():
        y = model(x)
    quantised = (y.clamp(-4, 4) * 1e3).round().to(torch.int32).numpy().tobytes()
    digest = hashlib.sha256(quantised).hexdigest()
    assert digest == EXPECTED_SEEDED_HASH, f"seeded output changed: {digest}"


EXPECTED_SEEDED_HASH = "7950eb8396d5929c3504e02d052815dc88a3fa5395f7ce4eeab3e903b4f16db3"


def test_cli_assets_verify_report_and_export_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vidpipe.obs.power as power

    monkeypatch.setattr(power, "on_mains_power", lambda: True)  # independent of the host's charger
    import vidpipe.assets as assets
    import vidpipe.config as config

    # Independent of this machine's generated clips (they are git-ignored; CI has none).
    monkeypatch.setattr(config, "default_clip_dir", lambda: tmp_path)
    monkeypatch.setattr(assets, "load_manifest", lambda path=None: {})
    res = runner.invoke(cli.app, ["assets", "verify"])
    assert res.exit_code == 0 and "0/0 clips verified" in res.output
    listed = {"clips": {"missing.mp4": {"sha256": "0" * 64}}}
    monkeypatch.setattr(assets, "load_manifest", lambda path=None: listed)
    res = runner.invoke(cli.app, ["assets", "verify"])
    assert res.exit_code == 1 and "missing.mp4" in res.output
    res = runner.invoke(
        cli.app, ["run", "-p", "A", "-m", "bogus", "-i", str(tmp_path / "x"), "-o", "o"]
    )
    assert res.exit_code == 1 and "error:" in res.output
    res = runner.invoke(cli.app, ["bench", "--matrix", "nope"])
    assert res.exit_code == 1 and "no matrix" in res.output
