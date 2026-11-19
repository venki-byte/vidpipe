"""NVDEC/NVENC against the CPU codecs: pixels, pitch, timestamps, flush, colour tags."""

from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("PyNvVideoCodec")
pytest.importorskip("av")

from vidpipe.assets import make_clip
from vidpipe.config import default_clip_dir
from vidpipe.io.decode import CpuDecoder, probe, read_all_times
from vidpipe.io.encode import CpuEncoder
from vidpipe.io.nvcodec import NvDecoder, NvEncoder, copy_planes_to_semiplanar
from vidpipe.obs.nvml import NvmlSampler

pytestmark = pytest.mark.gpu
TB = Fraction(1, 15360)
STEP = 512


def _small_clip(path: Path, w: int, h: int, n: int = 12) -> None:
    enc = CpuEncoder(path, w, h, Fraction(30), TB, codec="h264", crf=12)
    rng = np.random.default_rng(w * h)
    base = rng.integers(40, 200, (h * 3 // 2, w), dtype=np.uint8)
    for i in range(n):
        enc.encode(np.roll(base, i * 3, axis=1), i * STEP)
    enc.close()


@pytest.mark.parametrize(("w", "h"), [(96, 64), (100, 62), (130, 66)])
def test_nvdec_matches_cpu_decode_including_unaligned_widths(
    w: int, h: int, tmp_path: Path
) -> None:
    _small_clip(tmp_path / "c.mp4", w, h)
    cpu, gpu = CpuDecoder(tmp_path / "c.mp4"), NvDecoder(tmp_path / "c.mp4")
    a, b = list(cpu.frames()), list(gpu.frames())
    cpu.close(), gpu.close()
    assert len(a) == len(b) == 12  # the drain returns the latency frames
    assert [f.pts for f in a] == [f.pts for f in b]
    for x, y in zip(a, b, strict=True):
        assert y.data.is_cuda and tuple(y.data.shape) == x.data.shape
        got = y.data.cpu().numpy().astype(int)
        assert np.abs(got[:h] - x.data[:h].astype(int)).max() <= 1  # luma: exact or +-1
        assert np.abs(got[h:] - x.data[h:].astype(int)).max() <= 1  # chroma too


def test_nvdec_full_clip_frame_count_and_pts() -> None:
    clip = default_clip_dir() / "testsrc2_p540_h264.mp4"
    if not clip.is_file():
        pytest.skip("test clips not generated")
    d = NvDecoder(clip)
    frames = list(d.frames())
    d.close()
    assert len(frames) == 600
    assert [f.pts for f in frames] == [i * STEP for i in range(600)]


def test_copy_planes_drops_padding() -> None:
    h, w, pitch = 4, 6, 8
    buf = torch.arange(h * 3 // 2 * pitch, dtype=torch.int32).remainder(251).to(torch.uint8).cuda()
    luma = torch.as_strided(buf, (h, w, 1), (pitch, 1, 1))
    chroma = torch.as_strided(buf[h * pitch :], (h // 2, w // 2, 2), (pitch, 2, 1))
    out = copy_planes_to_semiplanar(luma, chroma)
    ref = buf.reshape(-1, pitch)[:, :w]
    assert torch.equal(out.cpu(), ref.cpu())


def test_nvenc_round_trip_keeps_frames_pts_and_tags(tmp_path: Path) -> None:
    w, h, n = 256, 144, 40
    enc = NvEncoder(tmp_path / "n.mp4", w, h, Fraction(30), TB, codec="hevc")
    rng = np.random.default_rng(1)
    frames = []
    for i in range(n):
        f = torch.from_numpy(rng.integers(30, 220, (h * 3 // 2, w), dtype=np.uint8)).cuda()
        frames.append(f)
        enc.encode(f, 7 + i * STEP)  # pts starts at a non-zero value on purpose
    enc.close()
    enc.close()  # idempotent
    assert enc.frames_written == n
    times = read_all_times(tmp_path / "n.mp4")
    assert times == [Fraction(7 + i * STEP) * TB for i in range(n)]
    info = probe(tmp_path / "n.mp4")
    assert info.codec == "hevc" and (info.width, info.height) == (w, h)
    assert info.color_matrix == "bt709" and info.color_range == "limited"
    dec = CpuDecoder(tmp_path / "n.mp4")
    assert len(list(dec.frames())) == n
    dec.close()


def test_nvenc_rejects_sizes_below_the_hardware_minimum(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs at least 129x33"):
        NvEncoder(tmp_path / "s.mp4", 128, 96, Fraction(30), TB, codec="hevc")


def test_nvenc_rejects_cpu_and_wrong_shape(tmp_path: Path) -> None:
    enc = NvEncoder(tmp_path / "x.mp4", 256, 144, Fraction(30), TB)
    with pytest.raises(TypeError, match="CUDA tensor"):
        enc.encode(np.zeros((72, 64), dtype=np.uint8), 0)
    with pytest.raises(ValueError, match="expected uint8"):
        enc.encode(torch.zeros(10, 10, dtype=torch.uint8, device="cuda"), 0)
    enc.close()


def test_hardware_engines_are_really_used(tmp_path: Path) -> None:
    """Decoder and encoder utilisation must be non-zero during a real run (no silent software path)."""
    clip = default_clip_dir() / "testsrc2_p1080_h264.mp4"
    if not clip.is_file():
        pytest.skip("test clips not generated")
    sampler = NvmlSampler(interval_s=0.1)
    sampler.start()
    dec = NvDecoder(clip)
    info = dec.info
    enc = NvEncoder(tmp_path / "hw.mp4", info.width, info.height, info.fps, info.time_base)
    t0 = time.perf_counter()
    for n, f in enumerate(dec.frames()):
        enc.encode(f.data, f.pts)
        if n >= 240:
            break
    enc.close()
    dec.close()
    tel = sampler.stop()
    assert tel.dec_util_mean is not None and max(tel.series["dec_util"]) > 0
    assert max(tel.series["enc_util"]) > 0
    assert time.perf_counter() - t0 < 120


def test_make_clip_still_works_beside_nvcodec(tmp_path: Path) -> None:
    rec = make_clip(tmp_path, "smptehdbars", "p540", "h264", seconds=1)
    assert (tmp_path / rec.filename).is_file()
