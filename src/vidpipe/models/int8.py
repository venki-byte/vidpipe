"""INT8 quantisation study: Q/DQ static quantisation, per-layer sensitivity, mixed precision.

Verified against onnxruntime 1.32.0 (``quantize_static`` with ``calibration_cache_path`` and
``calibration_providers``) and TensorRT 11.5 (no INT8 builder flag: INT8 comes from the Q/DQ
nodes of a strongly typed network).

Method
------
* Calibration data: random ``crop`` x ``crop`` RGB crops of frames from the generated test
  clips (testsrc2, mandelbrot, smptehdbars), converted with the NumPy reference. The model is
  fully convolutional, so crops see the same activation statistics as full frames, and
  calibration stays cheap.
* Quantisation: Q/DQ format, symmetric INT8 activations and per-channel symmetric INT8
  weights (TensorRT needs zero-point 0), only ``Conv`` nodes, MinMax calibration. Ranges
  are computed once and cached, so every variant uses identical ranges. Biases stay in
  float (``QuantizeBias=False``): TensorRT 11 rejects INT32 ``DequantizeLinear`` inputs.
* Sensitivity: for each Conv, a model with *only that layer* quantised is evaluated with
  ORT CUDA on held-out crops; PSNR against the FP32 output (peak 1.0) ranks the layers.
* Mixed precision: every Conv quantised except the ``keep_fp`` most sensitive ones.

Nothing here claims INT8 is faster or good enough: that is what the benchmark measures.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_CROP = 128
INPUT_NAME = "input"


def calibration_crops(
    clips: Sequence[Path], crops_per_clip: int, crop: int = DEFAULT_CROP, seed: int = 0
) -> list[np.ndarray]:
    """Random ``(1, 3, crop, crop)`` float32 RGB crops from evenly spaced frames of each clip."""
    from vidpipe.color import reference as ref
    from vidpipe.color.spec import resolve_color_spec
    from vidpipe.io.decode import CpuDecoder

    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    for clip in clips:
        dec = CpuDecoder(clip)
        info = dec.info
        spec, _ = resolve_color_spec(
            info.color_matrix, info.color_range, info.height, info.bit_depth
        )
        total = info.frame_count or 600
        wanted = set(np.linspace(0, total - 1, crops_per_clip).astype(int).tolist())
        for frame in dec.frames():
            if frame.index not in wanted:
                continue
            rgb = ref.semiplanar_to_rgb(frame.data, spec)
            y = int(rng.integers(0, rgb.shape[1] - crop + 1))
            x = int(rng.integers(0, rgb.shape[2] - crop + 1))
            out.append(np.ascontiguousarray(rgb[None, :, y : y + crop, x : x + crop]))
        dec.close()
    if not out:
        raise ValueError("no calibration crops could be read; generate the clips first.")
    return out


class _Reader:
    """``CalibrationDataReader`` over a list of input arrays."""

    def __init__(self, inputs: Sequence[np.ndarray]) -> None:
        self._it: Iterator[np.ndarray] = iter(inputs)

    def get_next(self) -> dict[str, np.ndarray] | None:
        item = next(self._it, None)
        return None if item is None else {INPUT_NAME: item}

    def rewind(self) -> None:  # pragma: no cover - not used by MinMax
        """Not supported; MinMax reads the data once."""


def conv_nodes(onnx_path: Path) -> list[str]:
    """Names of the Conv nodes in graph order."""
    import onnx

    return [n.name for n in onnx.load(str(onnx_path)).graph.node if n.op_type == "Conv"]


def quantize(
    fp32_onnx: Path,
    out: Path,
    calib: Sequence[np.ndarray],
    cache: Path,
    exclude: Sequence[str] = (),
    include: Sequence[str] | None = None,
    method: str = "minmax",
) -> Path:
    """Write a Q/DQ INT8 model. ``include`` restricts quantisation to those Conv nodes.

    ``method`` is ``minmax`` (full observed range) or ``percentile`` (99.999th percentile,
    which ignores rare activation outliers).
    """
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    if hasattr(ort, "preload_dlls"):  # GPU package only; the CPU package has no CUDA libraries
        ort.preload_dlls()  # the calibration session needs the CUDA 13 libraries too
    calibrate = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile}[
        method
    ]

    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        str(fp32_onnx),
        str(out),
        _Reader(calib),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv"],
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        nodes_to_quantize=list(include) if include is not None else None,
        nodes_to_exclude=list(exclude),
        calibrate_method=calibrate,
        calibration_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            "CalibPercentile": 99.999,
            "QuantizeBias": False,  # TensorRT rejects INT32 DequantizeLinear for biases
        },
        calibration_cache_path=str(cache),
    )
    return out


def psnr_vs(
    onnx_path: Path, inputs: Sequence[np.ndarray], references: Sequence[np.ndarray]
) -> float:
    """Mean PSNR (peak 1.0) of an ONNX model's outputs against reference outputs (ORT CUDA)."""
    import onnxruntime as ort

    from vidpipe.quality.metrics import psnr

    ort.preload_dlls()
    sess = ort.InferenceSession(
        str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("INT8 evaluation needs the ORT CUDA provider; run `vidpipe doctor`.")
    values = [
        psnr(ref, sess.run(None, {INPUT_NAME: x})[0], peak=1.0)
        for x, ref in zip(inputs, references, strict=True)
    ]
    finite = [v for v in values if np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("inf")


@dataclass
class LayerSensitivity:
    """PSNR when only this Conv is quantised (lower = more sensitive)."""

    node: str
    index: int
    psnr_db: float


@dataclass
class Int8Study:
    """Outputs of ``run_study``."""

    full_int8: str
    mixed: str
    kept_fp: list[str]
    psnr_full_db: float
    psnr_mixed_db: float
    layers: list[LayerSensitivity]
    method: str
    calib_crops: int
    eval_crops: int
    crop: int


def run_study(
    model: Any,
    clips: Sequence[Path],
    work_dir: Path,
    keep_fp: int = 3,
    calib_per_clip: int = 16,
    eval_per_clip: int = 4,
    crop: int = DEFAULT_CROP,
    method: str = "minmax",
) -> Int8Study:
    """Calibrate, scan per-layer sensitivity, write full-INT8 and mixed models, save a report."""
    import torch

    from vidpipe.models.export import export_onnx, model_fingerprint

    work_dir.mkdir(parents=True, exist_ok=True)
    fp32 = work_dir / f"fp32_{model_fingerprint(model)}.onnx"
    if not fp32.is_file():
        export_onnx(model, fp32, crop, crop)
    calib = calibration_crops(clips, calib_per_clip, crop, seed=0)
    evals = calibration_crops(clips, eval_per_clip, crop, seed=1)
    with torch.inference_mode():
        net = model.eval().float().cuda()
        refs = [net(torch.from_numpy(x).cuda()).cpu().numpy() for x in evals]
    cache = work_dir / f"calibration_{method}.cache"
    nodes = conv_nodes(fp32)
    layers = []
    for i, node in enumerate(nodes):
        path = quantize(
            fp32,
            work_dir / "single" / f"only_{i:02d}.onnx",
            calib,
            cache,
            include=[node],
            method=method,
        )
        layers.append(LayerSensitivity(node, i, psnr_vs(path, evals, refs)))
        log.info("sensitivity %2d %-20s %.2f dB", i, node, layers[-1].psnr_db)
    full = quantize(fp32, work_dir / "int8_full.onnx", calib, cache, method=method)
    worst = [s.node for s in sorted(layers, key=lambda s: s.psnr_db)[:keep_fp]]
    mixed = quantize(fp32, work_dir / "int8_mixed.onnx", calib, cache, exclude=worst, method=method)
    study = Int8Study(
        full_int8=str(full),
        mixed=str(mixed),
        kept_fp=worst,
        psnr_full_db=psnr_vs(full, evals, refs),
        psnr_mixed_db=psnr_vs(mixed, evals, refs),
        layers=layers,
        method=method,
        calib_crops=len(calib),
        eval_crops=len(evals),
        crop=crop,
    )
    (work_dir / f"int8_study_{method}_keep{keep_fp}.json").write_text(
        json.dumps(asdict(study), indent=2), encoding="utf-8"
    )
    return study
