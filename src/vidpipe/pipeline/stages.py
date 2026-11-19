"""Concrete stages. One set of classes, configured per pipeline variant (A to E).

Payloads between stages (``Item.data``):

* ``DecodeSource`` emits a semi-planar 4:2:0 frame ``(H*3//2, W)``: NumPy
  uint8/uint16 on the CPU decode path, a CUDA tensor of the same layout from GPU
  decoders.
* ``ToRgbStage`` emits a ``(1, 3, H, W)`` tensor on the GPU, normalised [0, 1], in
  the runner's dtype.
* ``InferStage`` emits ``(1, 3, H*s, W*s)``, same dtype and device.
* ``ToNv12Stage`` emits an NV12/P010 frame: NumPy for CPU encoders, a CUDA tensor
  for GPU encoders.
* ``EncodeStage`` is the sink; it emits the item with ``data=None``.

Ownership: stages never release their input (the executor does, after the stage
returns and its stream is synchronised). A stage that writes into a pool buffer
attaches the lease to its output item; the consumer's executor releases it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch

from vidpipe.color import kernels, torch_ops
from vidpipe.color import reference as np_color
from vidpipe.color.spec import ColorSpec
from vidpipe.pipeline.pool import BufferPool
from vidpipe.pipeline.stage import Item, Source, Stage, StageContext
from vidpipe.runners.base import Runner

log = logging.getLogger(__name__)

TO_RGB_MODES = ("numpy_f32_pageable", "torch_u8_pinned", "torch_gpu", "kernel_gpu")
TO_NV12_MODES = ("numpy", "torch_download", "torch_gpu", "kernel_gpu")


class NotAvailableError(RuntimeError):
    """A requested component is not available here. Never substituted silently."""


class DecodeSource(Source):
    """Yields decoded frames as items. ``decoder`` follows ``vidpipe.io.decode.Decoder``."""

    name = "decode"
    group = "decode"

    def __init__(self, decoder: Any, max_frames: int | None = None, start_frame: int = 0) -> None:
        self.decoder = decoder
        self.max_frames = max_frames
        self.start_frame = start_frame

    def items(self) -> Iterable[Item]:
        """Yield one item per frame, in presentation order."""
        tb = self.decoder.info.time_base
        for n, frame in enumerate(self.decoder.frames()):
            if n < self.start_frame:
                continue  # decode-and-discard up to the chunk start (key frame)
            if self.max_frames is not None and n >= self.start_frame + self.max_frames:
                return
            yield Item(frame.index, frame.pts, tb, frame.data)

    def teardown(self) -> None:
        """Close the decoder."""
        self.decoder.close()


class ToRgbStage(Stage):
    """NV12/P010 frame to a ``(1, 3, H, W)`` GPU tensor (see ``TO_RGB_MODES``)."""

    name = "to_rgb"
    group = "to_rgb"

    def __init__(
        self,
        mode: str,
        spec: ColorSpec,
        dtype: torch.dtype,
        device: str = "cuda",
        pool: BufferPool[torch.Tensor] | None = None,
    ) -> None:
        if mode not in TO_RGB_MODES:
            raise ValueError(f"unknown to_rgb mode {mode!r}. Use one of {TO_RGB_MODES}.")
        self.mode, self.spec, self.dtype = mode, spec, dtype
        self.device = torch.device(device)
        self.pool = pool
        self.uses_gpu = self.device.type == "cuda"
        self._pinned: torch.Tensor | None = None
        self._copy_done: torch.cuda.Event | None = None

    def _upload_pinned(self, frame: np.ndarray) -> torch.Tensor:
        """Copy into a reusable pinned buffer, then async-upload (variant B)."""
        if self._pinned is None or self._pinned.shape != frame.shape:
            self._pinned = torch.empty(
                frame.shape, dtype=torch.from_numpy(frame).dtype
            ).pin_memory()
            self._copy_done = torch.cuda.Event()
        elif self._copy_done is not None:
            self._copy_done.synchronize()  # previous async copy must finish before overwriting
        self._pinned.copy_(torch.from_numpy(frame))
        gpu = self._pinned.to(self.device, non_blocking=True)
        assert self._copy_done is not None
        self._copy_done.record()
        return gpu

    def process(self, item: Item) -> Iterable[Item]:
        """Convert one frame."""
        data = item.data
        lease = self.pool.acquire() if self.pool is not None else None
        out = lease.buffer[0] if lease is not None else None
        if self.mode == "numpy_f32_pageable":
            rgb = np_color.semiplanar_to_rgb(data, self.spec)  # float32 on the CPU
            t = torch.from_numpy(rgb).to(self.device)  # pageable upload
            t = t.to(self.dtype)
            if out is not None:
                out.copy_(t)
                t = out
        else:
            if self.mode == "torch_u8_pinned":
                data = self._upload_pinned(data)
            elif not isinstance(data, torch.Tensor):
                raise TypeError(
                    f"mode {self.mode!r} needs a CUDA tensor from a GPU decoder, got "
                    f"{type(data).__name__}. Use decode: nvdec or preprocess: torch_u8_pinned."
                )
            convert = (
                kernels.semiplanar_to_rgb
                if self.mode == "kernel_gpu"
                else torch_ops.semiplanar_to_rgb
            )
            t = convert(data, self.spec, self.dtype, out=out)
        batch = lease.buffer if lease is not None else t.unsqueeze(0)
        return [item.derive(batch, lease)]


class InferStage(Stage):
    """Run the model: ``(1, 3, H, W)`` to ``(1, 3, H*s, W*s)``."""

    name = "infer"
    group = "infer"
    uses_gpu = True

    def __init__(self, runner: Runner, pool: BufferPool[torch.Tensor] | None = None) -> None:
        self.runner = runner
        self.pool = pool

    def process(self, item: Item) -> Iterable[Item]:
        """Run the runner on the item's tensor."""
        lease = self.pool.acquire() if self.pool is not None else None
        y = self.runner.infer(item.data, out=lease.buffer if lease is not None else None)
        return [item.derive(y, lease)]

    def teardown(self) -> None:
        """Close the runner."""
        self.runner.close()


class ToNv12Stage(Stage):
    """RGB tensor to NV12/P010 (see ``TO_NV12_MODES``). Input is clamped to [0, 1]."""

    name = "to_nv12"
    group = "to_nv12"

    def __init__(self, mode: str, spec: ColorSpec, device: str = "cuda") -> None:
        if mode not in TO_NV12_MODES:
            raise ValueError(f"unknown to_nv12 mode {mode!r}. Use one of {TO_NV12_MODES}.")
        self.mode, self.spec = mode, spec
        self.uses_gpu = torch.device(device).type == "cuda"

    def process(self, item: Item) -> Iterable[Item]:
        """Convert one RGB tensor."""
        x = item.data[0]
        if self.mode == "numpy":
            rgb = x.float().clamp(0.0, 1.0).cpu().numpy()
            out: Any = np_color.rgb_to_semiplanar(rgb, self.spec)
        else:
            convert = (
                kernels.rgb_to_semiplanar
                if self.mode == "kernel_gpu"
                else torch_ops.rgb_to_semiplanar
            )
            nv12 = convert(x, self.spec)
            out = nv12.cpu().numpy() if self.mode == "torch_download" else nv12
        return [item.derive(out)]


class EncodeStage(Stage):
    """Sink: hand each NV12 frame to the encoder; finalise the file on flush/teardown."""

    name = "encode"
    group = "encode"

    def __init__(self, encoder: Any, gpu: bool = False) -> None:
        self.encoder = encoder
        self.uses_gpu = gpu

    def setup(self, ctx: StageContext) -> None:
        """Nothing to prepare; the encoder opened its file in its constructor."""

    def process(self, item: Item) -> Iterable[Item]:
        """Encode one frame at its original pts."""
        self.encoder.encode(item.data, item.pts)
        return [item.derive(None)]

    def flush(self) -> Iterable[Item]:
        """Flush and finalise the output file."""
        self.encoder.close()
        return ()

    def teardown(self) -> None:
        """Close the encoder (idempotent), so errors and cancellation still leave a valid file."""
        self.encoder.close()
