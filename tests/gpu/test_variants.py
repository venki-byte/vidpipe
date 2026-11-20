"""Variants C, D, E end to end on real clips (srvgg_x4, p540): frames, timestamps, equality."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytest.importorskip("PyNvVideoCodec")
pytest.importorskip("tensorrt")

from vidpipe.config import clip_filename, default_clip_dir, load_pipeline_config
from vidpipe.io.decode import probe, read_all_times
from vidpipe.pipeline.build import JobSpec, run_job

pytestmark = pytest.mark.gpu
FRAMES = 40
CLIP = default_clip_dir() / clip_filename("testsrc2", "p540", "h264")

needs_clip = pytest.mark.skipif(not CLIP.is_file(), reason="test clips not generated")


def _run(pid: str, tmp: Path, model: str = "srvgg_x4", frames: int = FRAMES) -> Path:
    out = tmp / f"{pid}.mp4"
    run_job(JobSpec(load_pipeline_config(pid), model, CLIP, out, max_frames=frames))
    return out


@needs_clip
@pytest.mark.parametrize("pid", ["C", "D", "E"])
def test_gpu_variant_output_shape_frames_timestamps(pid: str, tmp_path: Path) -> None:
    out = _run(pid, tmp_path)
    info = probe(out)
    assert (info.width, info.height, info.codec) == (3840, 2160, "hevc")
    assert info.color_matrix == "bt709" and info.color_range == "limited"
    expected = read_all_times(CLIP)[:FRAMES]
    assert read_all_times(out) == expected  # every timestamp identical to the input's


@needs_clip
def test_overlapped_variant_e_equals_sequential_variant_d(tmp_path: Path) -> None:
    d, e = _run("D", tmp_path), _run("E", tmp_path)
    assert hashlib.sha256(d.read_bytes()).hexdigest() == hashlib.sha256(e.read_bytes()).hexdigest()


@needs_clip
def test_identity_through_gpu_pipeline_keeps_resolution(tmp_path: Path) -> None:
    out = _run("D", tmp_path, model="identity", frames=20)
    info = probe(out)
    assert (info.width, info.height) == (960, 540)


@needs_clip
def test_fused_kernel_pipeline_matches_torch_op_pipeline(tmp_path: Path) -> None:
    import numpy as np

    from vidpipe.io.decode import CpuDecoder
    from vidpipe.quality.metrics import psnr

    base = load_pipeline_config("D")
    outs = {}
    for name, pre in (("ops", "torch_gpu"), ("kernel", "kernel_gpu")):
        out = tmp_path / f"{name}.mp4"
        cfg = base.model_copy(update={"preprocess": pre})
        run_job(JobSpec(cfg, "srvgg_x4", CLIP, out, max_frames=20))
        outs[name] = out
    a, b = CpuDecoder(outs["ops"]), CpuDecoder(outs["kernel"])
    values = []
    for x, y in zip(a.frames(), b.frames(), strict=True):
        h = x.data.shape[0] * 2 // 3
        values.append(psnr(x.data[:h], y.data[:h]))
    a.close(), b.close()
    assert len(values) == 20 and float(np.min(values)) > 50.0


@needs_clip
def test_isolated_worker_runs_a_job_and_returns_its_statistics(tmp_path: Path) -> None:
    from vidpipe.bench.isolation import run_job_isolated

    spec = JobSpec(load_pipeline_config("D"), "identity", CLIP, tmp_path / "w.mp4", max_frames=15)
    rec = run_job_isolated(spec)
    assert rec.stats.frames_out == 15 and len(rec.stats.group_cumulative) == 15
    assert rec.notes["sync_mode"] == "blocking" and rec.torch_peak_mb is not None
    assert read_all_times(tmp_path / "w.mp4") == read_all_times(CLIP)[:15]
