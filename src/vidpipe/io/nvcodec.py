"""NVDEC decode and NVENC encode through PyNvVideoCodec 2.2.4 (verified by running it).

Facts established by probing the installed package, which the code relies on:

* ``CreateDemuxer(path)`` is iterable and yields ``PacketData``; ``CreateDecoder(...)``
  ``.Decode(packet)`` returns a list of ``DecodedFrame`` in display order with exact stream
  pts (``getPTS()``, units of the stream time base). An empty ``PacketData()`` drains the
  decoder's latency frames.
* ``DecodedFrame.cuda()`` returns two CUDA-array-interface plane views with explicit
  strides: luma ``[H, W, 1]`` and interleaved chroma ``[H/2, W/2, 2]``; the row pitch is
  ``stride[0]`` and may exceed the width. The frame surface belongs to the decoder and
  is recycled, so each frame is copied into a tensor owned by the caller
  (a device-to-device copy, honouring the strides).
* The demuxer reports colour space and range as unspecified for streams PyAV reads as
  BT.709 limited, so stream metadata always comes from ``vidpipe.io.decode.probe``.
* ``Encode`` takes an object whose ``.cuda()`` returns plane views (luma ``[H,W,1]``,
  chroma ``[H/2,W/2,2]``); a raw array is rejected. A torch tensor is wrapped in
  ``_PlaneFrame`` (zero-copy). ``torch.Tensor.__dlpack__`` is not usable here (it is called
  with a positional stream argument that torch 2.14 does not accept).
* Packets are Annex-B; the first carries the parameter sets. The returned ``timestamp`` is
  a frame counter, not our pts, so pts are mapped by order and the counter is verified.
  B-frames are disabled (``bf=0``), so output order equals input order and dts = pts.

Synchronisation: NVDEC output is produced on the default stream; ``NvDecoder`` waits for it
before copying. ``NvEncoder.encode`` waits for the caller's current stream before handing
the buffer to NVENC.

Ownership: ``NvDecoder`` frames are new CUDA tensors owned by the caller. ``NvEncoder`` does
not keep a reference to the input tensor after ``encode`` returns.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch

from vidpipe.io.decode import DecodedFrame, StreamInfo, probe
from vidpipe.io.mux import Muxer

log = logging.getLogger(__name__)

NVENC_COLORSPACE = {"bt709": "bt709", "bt601": "bt601"}
NVENC_COLORRANGE = {"limited": "mpeg", "full": "jpeg"}
IDR_PICTURE_TYPE = 3  # observed: the first packet of every GOP reports picture_type 3


class _Plane:
    """Wraps a tensor as an object exposing only ``__cuda_array_interface__``."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor
        self.__cuda_array_interface__ = tensor.__cuda_array_interface__


class _PlaneFrame:
    """A semi-planar frame as NVENC wants it: ``cuda()`` returns the luma and chroma views."""

    def __init__(self, nv12: torch.Tensor, height: int, width: int) -> None:
        self._planes = [
            _Plane(nv12[:height].unsqueeze(-1)),
            _Plane(nv12[height:].reshape(height // 2, width // 2, 2)),
        ]

    def cuda(self) -> list[_Plane]:
        """Plane views, luma first."""
        return self._planes


def copy_planes_to_semiplanar(luma: torch.Tensor, chroma: torch.Tensor) -> torch.Tensor:
    """Pack strided plane views into one contiguous ``(H*3//2, W)`` tensor.

    ``luma`` is ``(H, W, 1)`` and ``chroma`` ``(H/2, W/2, 2)``, either possibly with a row
    pitch larger than the width. ``copy_`` honours strides, so padding never leaks in.
    """
    h, w = luma.shape[0], luma.shape[1]
    if chroma.shape[0] != h // 2 or chroma.shape[1] * 2 != w or chroma.shape[2] != 2:
        raise ValueError(
            f"plane shapes {tuple(luma.shape)} and {tuple(chroma.shape)} do not match."
        )
    out = torch.empty((h * 3 // 2, w), dtype=luma.dtype, device=luma.device)
    out[:h].copy_(luma[..., 0])
    out[h:].copy_(chroma.reshape(h // 2, w))
    return out


class NvDecoder:
    """GPU decode of H.264/HEVC files. Implements ``vidpipe.io.decode.Decoder``.

    ``frames()`` yields ``DecodedFrame`` whose ``data`` is a CUDA tensor ``(H*3//2, W)``,
    uint8 (NV12) for 8-bit or uint16 (MSB-aligned, P010-compatible) for 10-bit.
    """

    def __init__(self, path: Path, gpu_id: int = 0) -> None:
        import PyNvVideoCodec as nvc

        if not Path(path).is_file():
            raise FileNotFoundError(
                f"input video {path} not found. Generate the test clips with `vidpipe assets make`."
            )
        torch.zeros(1, device=f"cuda:{gpu_id}")  # torch owns the primary context first
        self.info: StreamInfo = probe(Path(path))
        self._nvc = nvc
        self._demux = nvc.CreateDemuxer(str(path))
        self._dec = nvc.CreateDecoder(
            gpuid=gpu_id, codec=self._demux.GetNvCodecId(), usedevicememory=True
        )
        self._device = torch.device("cuda", gpu_id)
        self._closed = False

    def _convert(self, index: int, frame: Any) -> DecodedFrame:
        torch.cuda.default_stream().synchronize()  # NVDEC output is queued on stream 0
        luma_v, chroma_v = frame.cuda()
        luma = torch.as_tensor(luma_v, device=self._device)
        chroma = torch.as_tensor(chroma_v, device=self._device)
        return DecodedFrame(index, int(frame.getPTS()), copy_planes_to_semiplanar(luma, chroma))

    def frames(self) -> Iterator[DecodedFrame]:
        """Yield frames in presentation order, including those held by decoder latency."""
        index = 0
        for packet in self._demux:
            for frame in self._dec.Decode(packet):
                yield self._convert(index, frame)
                index += 1
        for frame in self._dec.Decode(self._nvc.PacketData()):  # drain
            yield self._convert(index, frame)
            index += 1

    def close(self) -> None:
        """Release the decoder. Idempotent."""
        if not self._closed:
            self._closed = True
            self._dec = None
            self._demux = None


class NvEncoder:
    """NVENC encode of CUDA NV12 frames into a muxed file. Implements ``Encoder``.

    ``encode`` takes a contiguous CUDA uint8 tensor ``(H*3//2, W)`` and the frame's pts in
    the input time base. Output keeps every pts. ``close`` flushes, muxes the remaining
    packets and finalises the file; it is idempotent and checks that every frame produced
    a packet.
    """

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: Fraction,
        time_base: Fraction,
        codec: str = "hevc",
        preset: str | None = None,
        bit_depth: int = 8,
        color_matrix: str = "bt709",
        color_range: str = "limited",
        gop: int = 30,
    ) -> None:
        import PyNvVideoCodec as nvc

        if bit_depth != 8:
            raise NotImplementedError("NVENC 10-bit encode is not implemented (8-bit only).")
        if codec not in ("hevc", "h264"):
            raise ValueError(f"unsupported output codec {codec!r}. Use 'hevc' or 'h264'.")
        caps = nvc.GetEncoderCaps(0, codec)
        if width < caps["width_min"] or height < caps["height_min"]:
            raise ValueError(
                f"NVENC {codec} needs at least {caps['width_min']}x{caps['height_min']}, got "
                f"{width}x{height}. Use a larger resolution or a CPU encoder."
            )
        self._nvc = nvc
        self.width, self.height, self.frames_written = width, height, 0
        kwargs: dict[str, Any] = {
            "codec": codec,
            "bf": 0,
            "gop": gop,
            "fps": round(float(fps)),
            "colorspace": NVENC_COLORSPACE[color_matrix],
            "colorrange": NVENC_COLORRANGE[color_range],
        }
        if preset:
            kwargs["preset"] = preset
        torch.zeros(1, device="cuda")
        self._enc = nvc.CreateEncoder(width, height, "NV12", False, **kwargs)
        self._muxer = Muxer(
            path,
            width,
            height,
            fps,
            time_base,
            codec,
            extradata=bytes(self._enc.GetSequenceParams()),
            color_matrix=color_matrix,
            color_range=color_range,
        )
        self._pts: list[int] = []
        self._packets = 0
        self._closed = False

    def _write(self, packets: list[dict[str, Any]]) -> None:
        for p in packets:
            if p["timestamp"] != self._packets:
                raise RuntimeError(
                    f"NVENC returned frame counter {p['timestamp']} but packet {self._packets} "
                    "was expected; output order is not input order."
                )
            pts = self._pts[self._packets]
            self._muxer.write(bytes(p["data"]), pts, pts, p["picture_type"] == IDR_PICTURE_TYPE)
            self._packets += 1

    def encode(self, nv12: Any, pts: int) -> None:
        """Encode one CUDA NV12 frame at ``pts``."""
        if not isinstance(nv12, torch.Tensor) or not nv12.is_cuda:
            raise TypeError(
                f"NvEncoder needs a CUDA tensor, got {type(nv12).__name__}. "
                "Use a CPU encoder for CPU frames."
            )
        if nv12.dtype != torch.uint8 or tuple(nv12.shape) != (self.height * 3 // 2, self.width):
            raise ValueError(
                f"expected uint8 {(self.height * 3 // 2, self.width)}, got {nv12.dtype} "
                f"{tuple(nv12.shape)}."
            )
        nv12 = nv12.contiguous()
        torch.cuda.current_stream().synchronize()  # the frame was produced on this stream
        self._pts.append(pts)
        self._write(self._enc.Encode(_PlaneFrame(nv12, self.height, self.width)))
        self.frames_written += 1

    def close(self) -> None:
        """Flush NVENC, mux the remaining packets, finalise the file. Idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            self._write(self._enc.EndEncode())
            if self._packets != self.frames_written:
                raise RuntimeError(
                    f"NVENC produced {self._packets} packets for {self.frames_written} frames."
                )
        finally:
            self._muxer.close()
