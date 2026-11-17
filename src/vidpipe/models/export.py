"""ONNX export with dynamic height and width, and verification helpers.

Signature of ``torch.onnx.export`` checked against the installed torch 2.14.1
(``dynamo``, ``dynamic_axes``, ``opset_version`` exist). The export itself is UNTESTED:
``onnx`` is not installed here, so nothing has been exported or verified yet. The legacy
exporter (``dynamo=False``) is used because it takes ``dynamic_axes`` directly; revisit
if it is removed.

``verify_onnx`` needs onnxruntime (pending install). ``operator_list`` needs onnx.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import torch
from torch import nn

log = logging.getLogger(__name__)

DEFAULT_OPSET = 17
INPUT_NAME, OUTPUT_NAME = "input", "output"


def export_onnx(
    model: nn.Module,
    path: Path,
    height: int,
    width: int,
    dynamic: bool = True,
    opset: int = DEFAULT_OPSET,
) -> Path:
    """Export ``model`` (FP32, CPU) to ``path`` with example input ``(1, 3, H, W)``.

    With ``dynamic`` the batch, height and width axes are symbolic so one file serves
    every resolution (the TensorRT optimisation profile pins the ranges later).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 3, height, width, dtype=torch.float32)
    axes = (
        {INPUT_NAME: {0: "n", 2: "h", 3: "w"}, OUTPUT_NAME: {0: "n", 2: "H", 3: "W"}}
        if dynamic
        else None
    )
    torch.onnx.export(
        model.eval().cpu().float(),
        (example,),
        str(path),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes=axes,
        opset_version=opset,
        dynamo=False,
    )
    log.info("exported %s (opset %d, dynamic=%s)", path, opset, dynamic)
    return path


def operator_list(path: Path) -> dict[str, int]:
    """Count of each operator type in the ONNX graph (needs the ``onnx`` package)."""
    import onnx

    graph = onnx.load(str(path)).graph
    return dict(Counter(node.op_type for node in graph.node))


def verify_onnx(
    model: nn.Module, path: Path, shapes: list[tuple[int, int]], atol: float = 1e-4
) -> float:
    """Compare ONNX Runtime (CPU) against PyTorch at each ``(H, W)``; return the max abs error.

    Use shapes different from the export shape to prove the dynamic axes work. Raises
    ``AssertionError`` naming the shape if the error exceeds ``atol``.
    """
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    rng = np.random.default_rng(0)
    for h, w in shapes:
        x = rng.random((1, 3, h, w), dtype=np.float32)
        with torch.inference_mode():
            want = model.eval().cpu().float()(torch.from_numpy(x)).numpy()
        got = session.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
        err = float(np.abs(got - want).max())
        worst = max(worst, err)
        if err > atol:
            raise AssertionError(f"ONNX output differs from PyTorch at {h}x{w}: max error {err}")
    return worst
