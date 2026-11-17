"""Pure (no PyAV) parts of the I/O layer, plus PyAV round trips when av is installed."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from vidpipe.io.decode import color_name, plane_to_array, range_name
from vidpipe.io.encode import semiplanar_to_planes
from vidpipe.io.mux import plan_offsets


def test_color_names() -> None:
    assert color_name(1) == "bt709" and color_name(6) == "smpte170m"
    assert color_name(2) == "unspecified" and color_name(9) == "code9"
    assert color_name("x") is None
    assert range_name(1) == "limited" and range_name(2) == "full" and range_name(0) == "unspecified"


def test_plane_to_array_drops_padding_and_round_trips() -> None:
    rows, width, line = 4, 6, 8
    tight = np.arange(rows * width, dtype=np.uint8).reshape(rows, width)
    padded = np.zeros((rows, line), dtype=np.uint8)
    padded[:, :width] = tight
    got = plane_to_array(padded.tobytes(), line, rows, width)
    np.testing.assert_array_equal(got, tight)
    with pytest.raises(ValueError, match="plane buffer"):
        plane_to_array(b"\x00" * 5, line, rows, width)


def test_plane_to_array_uint16() -> None:
    rows, width, line = 2, 4, 12  # 4 uint16 = 8 bytes of data, 4 padding bytes
    tight = np.arange(rows * width, dtype=np.uint16).reshape(rows, width)
    padded = np.zeros((rows, line), dtype=np.uint8)
    padded[:, : width * 2] = tight.view(np.uint8).reshape(rows, width * 2)
    got = plane_to_array(padded.tobytes(), line, rows, width * 2, np.uint16)
    np.testing.assert_array_equal(got, tight)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_semiplanar_to_planes_and_back(dtype: type) -> None:
    h, w = 4, 6
    frame = np.arange(h * 3 // 2 * w, dtype=dtype).reshape(h * 3 // 2, w)
    itemsize = np.dtype(dtype).itemsize
    luma, chroma = semiplanar_to_planes(frame, h, w, (64, 64))
    assert luma.size == h * 64 and chroma.size == h // 2 * 64
    back_l = plane_to_array(luma.tobytes(), 64, h, w * itemsize, dtype)
    back_c = plane_to_array(chroma.tobytes(), 64, h // 2, w * itemsize, dtype)
    np.testing.assert_array_equal(np.concatenate([back_l, back_c]), frame)
    with pytest.raises(ValueError, match="does not match"):
        semiplanar_to_planes(frame[:-1], h, w, (64, 64))
    with pytest.raises(ValueError, match="smaller than"):
        semiplanar_to_planes(frame, h, w, (2, 2))


def test_plan_offsets() -> None:
    assert plan_offsets([30, 30, 12]) == [0, 30, 60]
    assert plan_offsets([]) == []


def test_pyav_round_trip_preserves_frames_and_times(tmp_path: Path) -> None:
    pytest.importorskip("av")
    from vidpipe.io.decode import CpuDecoder, read_all_times
    from vidpipe.io.encode import CpuEncoder

    w, h, n = 64, 48, 10
    tb = Fraction(1, 15360)
    step = 512  # 30 fps in this time base
    enc = CpuEncoder(tmp_path / "t.mp4", w, h, Fraction(30), tb, codec="h264")
    rng = np.random.default_rng(0)
    for i in range(n):
        enc.encode(rng.integers(16, 235, (h * 3 // 2, w), dtype=np.uint8), i * step)
    enc.close()
    enc.close()  # idempotent
    dec = CpuDecoder(tmp_path / "t.mp4")
    frames = list(dec.frames())
    dec.close()
    assert len(frames) == n and frames[0].data.shape == (h * 3 // 2, w)
    assert read_all_times(tmp_path / "t.mp4") == [Fraction(i * step) * tb for i in range(n)]
