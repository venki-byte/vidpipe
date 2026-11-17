"""Decoders: stream metadata, CPU decode through PyAV, timestamp and key-frame scans.

UNTESTED UNTIL PyAV IS INSTALLED: every function that calls ``av`` has never run.
The pure helpers (``color_name``, ``range_name``, ``plane_to_array``) are unit-tested.

Frame layout: semi-planar 4:2:0 ``(H*3//2, W)``: NumPy uint8 (NV12) for 8-bit, uint16
(P010, code in the high 10 bits) for 10-bit. Contiguous, with row padding removed:
FFmpeg planes are ``line_size`` bytes per row, usually larger than the width, so
every plane is copied row-aware (``plane_to_array``), never assumed tight.

Frames come out in presentation order with the stream's own pts. A GPU decoder
(``NvDecoder``, pending PyNvVideoCodec) returns the same layout as a CUDA tensor.

Ownership: ``DecodedFrame.data`` is a new array owned by the caller.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

import numpy as np

log = logging.getLogger(__name__)

# FFmpeg AVColorSpace / AVColorRange integer values.
_MATRIX_NAMES = {1: "bt709", 5: "bt470bg", 6: "smpte170m", 2: "unspecified", 0: "unspecified"}
_RANGE_NAMES = {1: "limited", 2: "full", 0: "unspecified"}


@dataclass(frozen=True)
class StreamInfo:
    """Video stream metadata. ``frame_count`` is None if the container does not say."""

    width: int
    height: int
    fps: Fraction
    time_base: Fraction
    codec: str
    bit_depth: int
    frame_count: int | None
    color_matrix: str | None
    color_range: str | None


@dataclass
class DecodedFrame:
    """One decoded frame (``data`` layout: see the module docstring)."""

    index: int
    pts: int
    data: Any


class Decoder(Protocol):
    """Anything that decodes a file into ``DecodedFrame`` objects."""

    info: StreamInfo

    def frames(self) -> Iterator[DecodedFrame]:
        """Yield frames in presentation order."""

    def close(self) -> None:
        """Release the file and any codec session. Idempotent."""


def color_name(value: Any) -> str | None:
    """FFmpeg colour-space code (int or IntEnum) to a name, or None if not an int."""
    try:
        return _MATRIX_NAMES.get(int(value), f"code{int(value)}")
    except (TypeError, ValueError):
        return None


def range_name(value: Any) -> str | None:
    """FFmpeg colour-range code to ``limited`` / ``full`` / ``unspecified``."""
    try:
        return _RANGE_NAMES.get(int(value), "unspecified")
    except (TypeError, ValueError):
        return None


def plane_to_array(
    buffer: Any, line_size: int, rows: int, row_bytes: int, dtype: Any = np.uint8
) -> np.ndarray:
    """Copy a pitched plane into a tight ``(rows, row_bytes/itemsize)`` array.

    ``buffer`` supports the buffer protocol (an ``av.VideoPlane``); each row is
    ``line_size`` bytes, of which the first ``row_bytes`` are image data.
    """
    raw = np.frombuffer(buffer, dtype=np.uint8)
    if raw.size < rows * line_size - (line_size - row_bytes):
        raise ValueError(
            f"plane buffer has {raw.size} bytes, need at least {rows} rows of line_size {line_size}."
        )
    padded = np.zeros(rows * line_size, dtype=np.uint8)
    padded[: raw.size] = raw[: rows * line_size]
    tight = padded.reshape(rows, line_size)[:, :row_bytes]
    return np.ascontiguousarray(tight).view(dtype)


def frame_to_semiplanar(frame: Any, bit_depth: int) -> np.ndarray:
    """Convert a PyAV ``VideoFrame`` to ``(H*3//2, W)`` NV12 (uint8) or P010 (uint16)."""
    fmt, itemsize, dtype = ("nv12", 1, np.uint8) if bit_depth == 8 else ("p010le", 2, np.uint16)
    f = frame if frame.format.name == fmt else frame.reformat(format=fmt)
    w, h = f.width, f.height
    luma = plane_to_array(f.planes[0], f.planes[0].line_size, h, w * itemsize, dtype)
    chroma = plane_to_array(f.planes[1], f.planes[1].line_size, h // 2, w * itemsize, dtype)
    return np.concatenate([luma, chroma], axis=0)


def probe(path: Path) -> StreamInfo:
    """Read stream metadata without decoding."""
    import av

    with av.open(str(path)) as container:
        s = container.streams.video[0]
        ctx = s.codec_context
        pix = ctx.pix_fmt or ""
        return StreamInfo(
            width=ctx.width,
            height=ctx.height,
            fps=Fraction(s.average_rate) if s.average_rate else Fraction(0),
            time_base=Fraction(s.time_base),
            codec=ctx.name,
            bit_depth=10 if "10" in pix else 8,
            frame_count=s.frames or None,
            color_matrix=color_name(ctx.colorspace),
            color_range=range_name(ctx.color_range),
        )


def read_all_pts(path: Path) -> list[int]:
    """Demux only: all packet pts values in presentation order (no decoding)."""
    import av

    with av.open(str(path)) as container:
        pts = [p.pts for p in container.demux(video=0) if p.pts is not None]
    return sorted(pts)


def read_all_times(path: Path) -> list[Fraction]:
    """Presentation times in seconds as exact fractions (robust to a rescaled time base)."""
    import av

    with av.open(str(path)) as container:
        tb = Fraction(container.streams.video[0].time_base)
        return sorted(Fraction(p.pts) * tb for p in container.demux(video=0) if p.pts is not None)


def key_frame_pts(path: Path) -> list[int]:
    """Presentation timestamps of key-frame packets (chunk boundaries)."""
    import av

    with av.open(str(path)) as container:
        return sorted(
            p.pts for p in container.demux(video=0) if p.is_keyframe and p.pts is not None
        )


class CpuDecoder:
    """Software (or FFmpeg-default) decode through PyAV. Implements ``Decoder``."""

    def __init__(self, path: Path) -> None:
        import av

        if not Path(path).is_file():
            raise FileNotFoundError(
                f"input video {path} not found. Generate the test clips with `vidpipe assets make`."
            )
        self.info = probe(Path(path))
        self._container = av.open(str(path))
        self._container.streams.video[0].thread_type = "AUTO"
        self._closed = False

    def frames(self) -> Iterator[DecodedFrame]:
        """Yield decoded frames in presentation order."""
        for index, frame in enumerate(self._container.decode(video=0)):
            if frame.pts is None:
                raise ValueError(f"frame {index} has no pts; the stream cannot be timestamped.")
            yield DecodedFrame(
                index, int(frame.pts), frame_to_semiplanar(frame, self.info.bit_depth)
            )

    def close(self) -> None:
        """Close the container. Idempotent."""
        if not self._closed:
            self._closed = True
            self._container.close()
