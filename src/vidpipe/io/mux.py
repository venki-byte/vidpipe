"""Muxing: write pre-encoded packets, and join chunk files without re-encoding.

UNTESTED UNTIL PyAV IS INSTALLED: nothing here has run. ``plan_offsets`` is pure and
unit-tested.

``Muxer`` is for the hardware encoder (NVENC, pending): it receives Annex-B packet
bytes with the frame's pts/dts and writes them with timestamps preserved.
``concat_chunks`` copies packets from several files into one, shifting each chunk's
timestamps so they continue where the previous chunk ended. No decode, no encode.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_CODEC_NAMES = {"hevc": "hevc", "h264": "h264"}


def plan_offsets(chunk_durations: Sequence[int]) -> list[int]:
    """Start offset of each chunk given each chunk's duration in time-base ticks."""
    offsets, total = [], 0
    for d in chunk_durations:
        offsets.append(total)
        total += d
    return offsets


class Muxer:
    """Write elementary-stream packets (Annex-B) into a container, keeping timestamps."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: Fraction,
        time_base: Fraction,
        codec: str = "hevc",
        extradata: bytes | None = None,
        color_matrix: str = "bt709",
        color_range: str = "limited",
    ) -> None:
        import av

        if codec not in _CODEC_NAMES:
            raise ValueError(f"unsupported codec {codec!r}. Use 'hevc' or 'h264'.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._time_base = time_base
        self._container = av.open(str(path), "w")
        self._stream = self._container.add_stream(_CODEC_NAMES[codec], rate=fps)
        self._stream.width, self._stream.height = width, height
        self._stream.time_base = time_base
        # PyAV opens an (unused) encoder context for this stream; keep its logging quiet.
        self._stream.options = {"x265-params": "log-level=none"} if codec == "hevc" else {}
        if extradata:
            self._stream.codec_context.extradata = extradata
        try:  # container-level colour tags (the hardware encoder does not write VUI tags)
            ctx = self._stream.codec_context
            ctx.colorspace = {"bt709": 1, "bt601": 6}[color_matrix]
            ctx.color_range = {"limited": 1, "full": 2}[color_range]
        except Exception as exc:
            log.warning("could not set colour tags: %s", exc)
        self._closed = False

    def write(self, packet_bytes: bytes, pts: int, dts: int | None, is_key: bool) -> None:
        """Mux one packet. ``dts`` defaults to ``pts`` when the encoder has no B-frames."""
        import av

        packet = av.Packet(packet_bytes)
        packet.stream = self._stream
        packet.pts = pts
        packet.dts = pts if dts is None else dts
        packet.time_base = self._time_base
        packet.is_keyframe = is_key
        self._container.mux(packet)

    def close(self) -> None:
        """Finalise the file. Idempotent."""
        if not self._closed:
            self._closed = True
            self._container.close()


def _first_pts(path: Path) -> int:
    """Presentation timestamp of the first displayed frame of a chunk (the smallest pts)."""
    import av

    with av.open(str(path)) as chunk:
        values = [p.pts for p in chunk.demux(chunk.streams.video[0]) if p.pts is not None]
    if not values:
        raise ValueError(f"chunk {path} has no packets.")
    return int(min(values))


def concat_chunks(chunk_paths: Sequence[Path], out_path: Path) -> None:
    """Concatenate chunk files by copying packets (no re-encode). Satisfies ``Concatenator``."""
    import av

    if not chunk_paths:
        raise ValueError("concat_chunks needs at least one chunk.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(chunk_paths[0])) as first:
        template = first.streams.video[0]
        out = av.open(str(out_path), "w")
        out_stream: Any = out.add_stream_from_template(template)
    prev_end = 0  # end of everything written so far, in output ticks
    try:
        for path in chunk_paths:
            first_pts = _first_pts(path)
            # Chunks produced by this project already carry absolute timestamps: shift only
            # if the chunk would otherwise overlap what came before (chunks that restart at 0).
            offset = max(0, prev_end - first_pts)
            last_end = prev_end
            with av.open(str(path)) as chunk:
                stream = chunk.streams.video[0]
                if Fraction(stream.time_base) != Fraction(out_stream.time_base):
                    log.warning("chunk %s has a different time base; timestamps may drift", path)
                for packet in chunk.demux(stream):
                    if packet.pts is None or packet.dts is None:
                        continue  # flush packet
                    packet.pts += offset
                    packet.dts += offset
                    last_end = max(last_end, packet.pts + (packet.duration or 0))
                    packet.stream = out_stream
                    out.mux(packet)
            prev_end = last_end
    finally:
        out.close()
