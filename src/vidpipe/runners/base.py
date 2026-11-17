"""The ``Runner`` protocol: a model that takes and returns CUDA tensors.

A runner hides *how* the model executes (PyTorch, ONNX Runtime, TensorRT) behind
one interface so pipeline stages never care. Implementations:
``TorchRunner`` (this file's sibling). ``OrtRunner`` and ``TrtRunner`` are
pending until onnxruntime-gpu and tensorrt are installed and their APIs verified.

Ownership: ``infer`` returns a tensor the caller owns. If ``out`` is given the
result is written into it and ``out`` is returned (so a pool buffer can be
reused); ``out`` must already have the right shape, dtype and device.
"""

from __future__ import annotations

from typing import Any, Protocol

import torch

PRECISION_DTYPES: dict[str, torch.dtype] = {"fp32": torch.float32, "fp16": torch.float16}


def dtype_for(precision: str) -> torch.dtype:
    """Map ``"fp32"``/``"fp16"`` to a torch dtype, with a clear error otherwise."""
    try:
        return PRECISION_DTYPES[precision]
    except KeyError:
        raise ValueError(
            f"unsupported precision {precision!r}. Use one of {sorted(PRECISION_DTYPES)}."
        ) from None


def check_input(x: torch.Tensor, dtype: torch.dtype, device: torch.device) -> None:
    """Validate a runner input: ``(N, 3, H, W)``, the runner's dtype and device."""
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"runner input must have shape (N, 3, H, W), got {tuple(x.shape)}.")
    if x.dtype != dtype:
        raise TypeError(
            f"runner expects {dtype} input, got {x.dtype}. Convert in the colour stage."
        )
    if x.device.type != device.type:
        raise ValueError(f"runner is on {device} but the input is on {x.device}.")


class Runner(Protocol):
    """Model executor over CUDA tensors."""

    name: str
    precision: str
    upscale: int
    fallbacks: list[str]

    def load(self, height: int, width: int) -> None:
        """Prepare for inputs of ``(N, 3, height, width)`` (build/warm up)."""

    def infer(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """Run the model on ``(N, 3, H, W)``; return ``(N, 3, H*s, W*s)``."""

    def close(self) -> None:
        """Release resources. Idempotent."""


def describe(runner: Any) -> str:
    """Short human description for logs and results."""
    return f"{runner.name}/{runner.precision}"
