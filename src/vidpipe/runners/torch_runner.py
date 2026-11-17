"""PyTorch runner: eager execution of an ``nn.Module`` under ``inference_mode``.

Input ``(N, 3, H, W)`` in the runner's dtype on the runner's device; output
``(N, 3, H*s, W*s)`` same dtype and device. Ownership: output is a new tensor
unless ``out`` is passed (then the result is copied into ``out``; the copy is
the price of eager mode, which allocates its own output).
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from vidpipe.runners.base import check_input, dtype_for

log = logging.getLogger(__name__)


class TorchRunner:
    """Run ``model`` with PyTorch at ``precision`` on ``device``."""

    name = "torch"

    def __init__(
        self,
        model: nn.Module,
        precision: str = "fp16",
        device: str = "cuda",
        fallbacks: list[str] | None = None,
    ) -> None:
        self.precision = precision
        self.dtype = dtype_for(precision)
        self.device = torch.device(device)
        if self.dtype == torch.float16 and self.device.type == "cpu":
            raise ValueError("FP16 on CPU is not supported here. Use fp32, or device='cuda'.")
        self.upscale = int(getattr(model, "upscale", 1))
        self.fallbacks = list(fallbacks or [])
        self.model = model.to(device=self.device, dtype=self.dtype).eval()

    def load(self, height: int, width: int) -> None:
        """Warm up on a zero tensor so cuDNN autotune and allocation happen before timing."""
        x = torch.zeros(1, 3, height, width, dtype=self.dtype, device=self.device)
        self.infer(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        log.debug("TorchRunner warmed up at %dx%d", width, height)

    def infer(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """Run the model. See the module docstring for shapes and ownership."""
        check_input(x, self.dtype, self.device)
        with torch.inference_mode():
            y = self.model(x)
        if out is None:
            return y
        if out.shape != y.shape or out.dtype != y.dtype:
            raise ValueError(
                f"out has shape/dtype {tuple(out.shape)}/{out.dtype}, "
                f"expected {tuple(y.shape)}/{y.dtype}."
            )
        out.copy_(y)
        return out

    def close(self) -> None:
        """Drop the model reference (frees its weights)."""
        self.model = nn.Identity()
