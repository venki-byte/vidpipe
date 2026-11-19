"""PyAV paths: 10-bit round trip, key frames, chunk concat without re-encode, probe metadata."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("av")

from vidpipe.io.decode import (
    CpuDecoder,
    key_frame_pts,
    probe,
    read_all_pts,
    read_all_times,
)
from vidpipe.io.encode import CpuEncoder
from vidpipe.io.mux import concat_chunks

TB = Fraction(1, 15360)
STEP = 512


def _encode(
    path: Path, n: int, w: int = 64, h: int = 48, bit_depth: int = 8, start: int = 0
) -> None:
    enc = CpuEncoder(
        path,
        w,
        h,
        Fraction(30),
        TB,
        codec="hevc" if bit_depth == 10 else "h264",
        bit_depth=bit_depth,
    )
    rng = np.random.default_rng(start)
    dtype = np.uint8 if bit_depth == 8 else np.uint16
    for i in range(n):
        lo, hi = (16, 235) if bit_depth == 8 else (64 << 6, 940 << 6)
        frame = rng.integers(lo, hi, (h * 3 // 2, w)).astype(dtype)
        enc.encode(frame, (start + i) * STEP)
    enc.close()


def test_probe_reports_stream_metadata(tmp_path: Path) -> None:
    _encode(tmp_path / "a.mp4", 5)
    info = probe(tmp_path / "a.mp4")
    assert (info.width, info.height, info.codec) == (64, 48, "h264")
    assert info.fps == 30 and info.bit_depth == 8
    assert info.color_matrix == "bt709" and info.color_range == "limited"  # tags were written


def test_ten_bit_round_trip_returns_p010_layout(tmp_path: Path) -> None:
    _encode(tmp_path / "t.mp4", 4, bit_depth=10)
    info = probe(tmp_path / "t.mp4")
    assert info.bit_depth == 10 and info.codec == "hevc"
    dec = CpuDecoder(tmp_path / "t.mp4")
    frames = list(dec.frames())
    dec.close()
    assert len(frames) == 4 and frames[0].data.dtype == np.uint16
    assert frames[0].data.shape == (48 * 3 // 2, 64)
    assert (frames[0].data & 0x3F).max() == 0  # 10-bit code lives in the high bits


def test_decode_matches_encoded_luma_within_codec_loss(tmp_path: Path) -> None:
    # A flat luma plane survives lossy coding almost exactly.
    enc = CpuEncoder(tmp_path / "f.mp4", 64, 48, Fraction(30), TB, codec="h264", crf=10)
    flat = np.full((72, 64), 128, dtype=np.uint8)
    for i in range(3):
        enc.encode(flat, i * STEP)
    enc.close()
    dec = CpuDecoder(tmp_path / "f.mp4")
    got = next(iter(dec.frames())).data
    dec.close()
    assert np.abs(got.astype(int) - 128).max() <= 2


def test_key_frames_and_all_pts(tmp_path: Path) -> None:
    _encode(tmp_path / "k.mp4", 12)
    keys = key_frame_pts(tmp_path / "k.mp4")
    assert keys and keys[0] == 0
    assert read_all_pts(tmp_path / "k.mp4") == [i * STEP for i in range(12)]


def test_concat_without_reencoding_keeps_every_frame_and_continues_time(tmp_path: Path) -> None:
    _encode(tmp_path / "c0.mp4", 6, start=0)
    _encode(tmp_path / "c1.mp4", 6, start=0)  # same timestamps again: concat must shift them
    concat_chunks([tmp_path / "c0.mp4", tmp_path / "c1.mp4"], tmp_path / "all.mp4")
    times = read_all_times(tmp_path / "all.mp4")
    assert len(times) == 12 and times == sorted(times) and len(set(times)) == 12
    assert times[6] - times[5] == Fraction(STEP) * TB  # no gap and no overlap at the seam
    dec = CpuDecoder(tmp_path / "all.mp4")
    assert len(list(dec.frames())) == 12
    dec.close()


def test_missing_input_names_the_fix(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="vidpipe assets make"):
        CpuDecoder(tmp_path / "nope.mp4")
