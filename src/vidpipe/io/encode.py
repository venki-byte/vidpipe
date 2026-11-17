"""Encoders: CPU encode (libx264 / libx265) through PyAV, with exact timestamps.

UNTESTED UNTIL PyAV IS INSTALLED: every function that calls ``av`` has never run.
``semiplanar_to_planes`` (the pure part) is unit-tested.

Input frames: NV12 ``(H*3//2, W)`` uint8, or P010 uint16 (MSB-aligned) for 10-bit.
Timestamps: the output stream uses the INPUT time base and each frame's pts is set
explicitly, so no timestamp is regenerated. Whether the container rescales the time
base is checked by comparing exact times (``read_all_times``), not raw pts.
Ownership: the encoder owns its container; ``close`` flushes and finalises and is
idempotent, so cancellation and errors still leave a playable file.
"""

from __future__ import annotations

import logging
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

import numpy as np

log = logging.getLogger(__name__)

_LIBS = {"hevc": "libx265", "h264": "libx264"}
_PIX_FMT = {8: "yuv420p", 10: "yuv420p10le"}
_SEMIPLANAR_FMT = {8: "nv12", 10: "p010le"}
_COLORSPACE_CODE = {"bt709": 1, "bt601": 6}
_RANGE_CODE = {"limited": 1, "full": 2}


class Encoder(Protocol):
    """Anything that encodes NV12 frames at given timestamps into a file."""

    frames_written: int

    def encode(self, nv12: Any, pts: int) -> None:
        """Encode one frame."""

    def close(self) -> None:
        """Flush and finalise the file. Idempotent."""


def semiplanar_to_planes(
    nv12: np.ndarray, height: int, width: int, line_sizes: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Lay a tight ``(H*3/2, W)`` frame into two byte buffers with the given line sizes.

    Returns ``(luma_bytes, chroma_bytes)`` flat ``uint8`` arrays sized ``rows*line_size``,
    ready for ``VideoPlane.update``. Handles uint16 (P010) by viewing as bytes.
    """
    raw = np.ascontiguousarray(nv12)
    row_bytes = width * raw.dtype.itemsize
    rows_total = height * 3 // 2
    if raw.shape != (rows_total, width):
        raise ValueError(f"frame shape {raw.shape} does not match {(rows_total, width)}.")
    as_bytes = raw.view(np.uint8).reshape(rows_total, row_bytes)
    out = []
    for part, line in zip((as_bytes[:height], as_bytes[height:]), line_sizes, strict=True):
        if line < row_bytes:
            raise ValueError(f"line_size {line} is smaller than the row of {row_bytes} bytes.")
        buf = np.zeros((part.shape[0], line), dtype=np.uint8)
        buf[:, :row_bytes] = part
        out.append(buf.reshape(-1))
    return out[0], out[1]


def open_video_output(
    path: Path,
    width: int,
    height: int,
    fps: Fraction,
    time_base: Fraction,
    codec: str = "hevc",
    preset: str | None = None,
    crf: int | None = None,
    bit_depth: int = 8,
    color_matrix: str = "bt709",
    color_range: str = "limited",
    gop: int | None = None,
) -> tuple[Any, Any]:
    """Open an output container with one configured video stream; return ``(container, stream)``."""
    import av

    if codec not in _LIBS:
        raise ValueError(f"unsupported output codec {codec!r}. Use 'hevc' or 'h264'.")
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), "w")
    stream = container.add_stream(_LIBS[codec], rate=fps)
    stream.width, stream.height = width, height
    stream.pix_fmt = _PIX_FMT[bit_depth]
    stream.time_base = time_base
    ctx = stream.codec_context
    ctx.time_base = time_base
    options: dict[str, str] = {}
    if preset:
        options["preset"] = preset
    if crf is not None:
        options["crf"] = str(crf)
    if gop:
        ctx.gop_size = gop
        key = "x265-params" if codec == "hevc" else "x264-params"
        options[key] = f"keyint={gop}:min-keyint={gop}:scenecut=0"
    if codec == "hevc":
        options.setdefault("x265-params", "log-level=error")
    stream.options = options
    try:  # colour tags: failing to set them must be visible, not silent
        ctx.colorspace = _COLORSPACE_CODE[color_matrix]
        ctx.color_range = _RANGE_CODE[color_range]
    except Exception as exc:
        log.warning("could not set colour tags (%s %s): %s", color_matrix, color_range, exc)
    return container, stream


class CpuEncoder:
    """libx264 / libx265 encode via PyAV. Implements ``Encoder``."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: Fraction,
        time_base: Fraction,
        codec: str = "hevc",
        preset: str | None = None,
        crf: int | None = None,
        bit_depth: int = 8,
        color_matrix: str = "bt709",
        color_range: str = "limited",
    ) -> None:
        self.path, self.width, self.height = Path(path), width, height
        self.time_base, self.bit_depth = time_base, bit_depth
        self.frames_written = 0
        self._container, self._stream = open_video_output(
            self.path, width, height, fps, time_base, codec, preset, crf, bit_depth,
            color_matrix, color_range,
        )  # fmt: skip
        self._closed = False

    def encode(self, nv12: Any, pts: int) -> None:
        """Encode one NV12/P010 frame (NumPy) at ``pts`` in the input time base."""
        import av

        fmt = _SEMIPLANAR_FMT[self.bit_depth]
        frame = av.VideoFrame(self.width, self.height, fmt)
        planes = semiplanar_to_planes(
            np.asarray(nv12), self.height, self.width,
            (frame.planes[0].line_size, frame.planes[1].line_size),
        )  # fmt: skip
        for plane, data in zip(frame.planes, planes, strict=True):
            plane.update(data)
        frame.pts = pts
        frame.time_base = self.time_base
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        self.frames_written += 1

    def close(self) -> None:
        """Flush the encoder and finalise the container. Idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            for packet in self._stream.encode(None):
                self._container.mux(packet)
        finally:
            self._container.close()
