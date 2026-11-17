"""Identity model: output equals input.

It exists so that everything *around* the model (decode, colour conversion,
queues, encode, muxing) can be tested for correctness with a known answer: if
the model changes nothing, any difference between input and output video was
introduced by the pipeline.

Input:  ``(N, 3, H, W)`` float RGB in ``[0, 1]``, any device.
Output: a tensor with the same shape, dtype, device and values. It is a new
tensor (not the input object), so pool-buffer ownership rules stay the same as
for a real model.
"""

from __future__ import annotations

import torch
from torch import nn


class Identity(nn.Module):
    """Returns a copy of its input. ``upscale`` is 1."""

    upscale: int = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x`` unchanged, as a new tensor."""
        # ``x + 0`` rather than ``x.clone()``: it exports to a real ONNX node (Add), so
        # the ONNX Runtime and TensorRT graphs are not empty and their output is a
        # distinct buffer, exactly as with a real model.
        return x + 0
