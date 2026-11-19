"""ONNX Runtime runner: CUDA provider with IO binding on torch tensor memory.

Verified against onnxruntime-gpu 1.32.0 (CUDA 13 build) running next to PyTorch cu126:
``onnxruntime.preload_dlls()`` is needed so the CUDA 13 libraries (installed by
``pip install "onnxruntime-gpu[cuda,cudnn]"``) are found; the CUDA 12 and 13 libraries
have different DLL names and coexist in one process.

Active providers are asserted: a session that silently fell back to the CPU provider
would be 10-100x slower and look correct, so ``load`` raises instead.

IO binding: inputs and outputs are bound by device pointer (``tensor.data_ptr()``), so
no NumPy and no host copy is on the hot path. ORT runs on its own CUDA stream, so
``infer`` synchronises the torch stream before the run and the ORT outputs after it.

Ownership: ``infer`` returns a new tensor unless ``out`` is given (then ORT writes
straight into ``out``). The input tensor must stay alive and unmodified until return.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vidpipe.models.export import INPUT_NAME, OUTPUT_NAME, export_onnx, model_fingerprint
from vidpipe.runners.base import check_input, dtype_for

log = logging.getLogger(__name__)

_NP_DTYPE = {torch.float32: np.float32, torch.float16: np.float16}


class OrtRunner:
    """Run ``model`` through ONNX Runtime's CUDA execution provider."""

    name = "ort"

    def __init__(
        self,
        model: nn.Module,
        precision: str = "fp16",
        onnx_dir: Path | None = None,
        device_id: int = 0,
        fallbacks: list[str] | None = None,
    ) -> None:
        from vidpipe.config import artifacts_dir

        self.precision = precision
        self.dtype = dtype_for(precision)
        self.device = torch.device("cuda", device_id)
        self.device_id = device_id
        self.upscale = int(getattr(model, "upscale", 1))
        self.fallbacks = list(fallbacks or [])
        self._model = model
        self._dir = onnx_dir or artifacts_dir() / "models"
        self._session: object | None = None

    def load(self, height: int, width: int) -> None:
        """Export the ONNX file (if needed), create the session, assert CUDA, warm up."""
        import onnxruntime as ort

        ort.preload_dlls()
        path = self._dir / (
            f"{type(self._model).__name__}_{model_fingerprint(self._model)}_{self.precision}.onnx"
        )
        if not path.is_file():
            export_onnx(self._model, path, height, width, dtype=self.dtype)
        session = ort.InferenceSession(
            str(path),
            providers=[
                ("CUDAExecutionProvider", {"device_id": self.device_id}),
                "CPUExecutionProvider",
            ],
        )
        active = session.get_providers()
        if not active or active[0] != "CUDAExecutionProvider":
            raise RuntimeError(
                f"ONNX Runtime did not activate CUDAExecutionProvider (active: {active}). "
                "Install `onnxruntime-gpu[cuda,cudnn]` and check `vidpipe doctor`."
            )
        self._session = session
        self.infer(torch.zeros(1, 3, height, width, dtype=self.dtype, device=self.device))
        log.debug("OrtRunner ready, providers %s", active)

    def infer(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """Run the model with IO binding. See the module docstring."""
        if self._session is None:
            raise RuntimeError("OrtRunner.load() must be called before infer().")
        check_input(x, self.dtype, self.device)
        if not x.is_contiguous():
            x = x.contiguous()
        n, _, h, w = x.shape
        shape = (n, 3, h * self.upscale, w * self.upscale)
        if out is None:
            out = torch.empty(shape, dtype=self.dtype, device=self.device)
        elif tuple(out.shape) != shape or out.dtype != self.dtype:
            raise ValueError(
                f"out must be {shape} {self.dtype}, got {tuple(out.shape)} {out.dtype}."
            )
        np_dtype = _NP_DTYPE[self.dtype]
        io = self._session.io_binding()  # type: ignore[attr-defined]
        io.bind_input(INPUT_NAME, "cuda", self.device_id, np_dtype, tuple(x.shape), x.data_ptr())
        io.bind_output(OUTPUT_NAME, "cuda", self.device_id, np_dtype, shape, out.data_ptr())
        torch.cuda.current_stream().synchronize()  # inputs were produced on the torch stream
        self._session.run_with_iobinding(io)  # type: ignore[attr-defined]
        io.synchronize_outputs()
        return out

    def providers(self) -> list[str]:
        """Active providers of the session (empty before ``load``)."""
        return [] if self._session is None else list(self._session.get_providers())  # type: ignore[attr-defined]

    def close(self) -> None:
        """Drop the session."""
        self._session = None
