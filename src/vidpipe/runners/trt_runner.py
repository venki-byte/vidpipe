"""TensorRT runner: engine built through the Python API, cached, run on bound tensor addresses.

Verified against tensorrt 11.5.0.63. Two facts that differ from older TensorRT and from
memory: there are NO ``FP16``/``INT8`` builder flags any more. Precision comes from the
network's own types (``STRONGLY_TYPED`` network), so an FP16 engine is built from an FP16
ONNX file (``export_onnx(dtype=torch.float16)``). ``trtexec`` is not shipped in the pip
wheels, hence the Python builder.

Engine cache (ADR 0005): the file name is a hash of the ONNX bytes, GPU name and compute
capability, TensorRT version, precision, optimisation profile and workspace limit. A
cache miss builds; a deserialisation failure deletes the file and rebuilds (logged).

Optimisation profile: one profile per ``load(height, width)`` with
``min = (1,3,H/2,W/2)``, ``opt = max = (max_batch,3,H,W)`` rounded to even sizes. The
builder workspace is capped (``workspace_mb``) to keep the build inside the VRAM budget.

Execution: tensor addresses are set on the torch tensors' device pointers and the
engine runs with ``execute_async_v3`` on the current torch stream, so no host copy and
no synchronisation happen inside ``infer``. Ownership: ``infer`` returns a new tensor
unless ``out`` is given; both input and output must stay alive until the stream is done.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from vidpipe.models.export import INPUT_NAME, OUTPUT_NAME, export_onnx, model_fingerprint
from vidpipe.runners.base import check_input, dtype_for

log = logging.getLogger(__name__)

DEFAULT_WORKSPACE_MB = 1024
_TRT_TO_TORCH = {"HALF": torch.float16, "FLOAT": torch.float32}


def engine_cache_key(
    onnx_bytes: bytes,
    gpu_name: str,
    compute_capability: tuple[int, int],
    trt_version: str,
    precision: str,
    profile: tuple[tuple[int, ...], ...],
    workspace_mb: int,
    opt_level: int | None = None,
) -> str:
    """Cache key per ADR 0005: every component that can change the engine changes the key."""
    h = hashlib.sha256()
    h.update(hashlib.sha256(onnx_bytes).digest())
    h.update(
        repr(
            (gpu_name, compute_capability, trt_version, precision, profile, workspace_mb, opt_level)
        ).encode()
    )
    return h.hexdigest()[:24]


class TrtRunner:
    """Run ``model`` as a TensorRT engine."""

    name = "trt"

    def __init__(
        self,
        model: nn.Module,
        precision: str = "fp16",
        cache_dir: Path | None = None,
        workspace_mb: int = DEFAULT_WORKSPACE_MB,
        max_batch: int = 1,
        opt_level: int | None = None,
        verbose_build: bool = False,
        onnx_path: Path | None = None,
        label: str | None = None,
        fallbacks: list[str] | None = None,
    ) -> None:
        from vidpipe.config import artifacts_dir

        self.precision = precision
        self.dtype = dtype_for(precision)
        self.device = torch.device("cuda")
        self.upscale = int(getattr(model, "upscale", 1))
        self.fallbacks = list(fallbacks or [])
        self.workspace_mb, self.max_batch = workspace_mb, max_batch
        self.opt_level, self.verbose_build = opt_level, verbose_build
        self._onnx_override = onnx_path
        self.label = label or precision  # engine-cache label, e.g. 'int8' for a Q/DQ model
        self._model = model
        self._root = cache_dir or artifacts_dir()
        self._engine: Any = None
        self._context: Any = None
        self.build_seconds: float | None = None
        self.engine_path: Path | None = None
        self.layer_report_path: Path | None = None
        self.cache_hit: bool | None = None

    # -- build / load --------------------------------------------------------

    @staticmethod
    def _round_even(v: int) -> int:
        return max(2, v - v % 2)

    def _profile_shapes(self, h: int, w: int) -> tuple[tuple[int, ...], ...]:
        lo = (1, 3, self._round_even(h // 2), self._round_even(w // 2))
        top = (self.max_batch, 3, h, w)
        return lo, top, top

    def _build(self, onnx_bytes: bytes, shapes: tuple[tuple[int, ...], ...], trt: Any) -> bytes:
        logger = trt.Logger(trt.Logger.INFO if self.verbose_build else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        flag = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        network = builder.create_network(flag)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(onnx_bytes):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT could not parse the ONNX model: {errors}")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace_mb << 20)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if self.opt_level is not None:
            config.builder_optimization_level = self.opt_level
        profile = builder.create_optimization_profile()
        profile.set_shape(INPUT_NAME, *shapes)
        config.add_optimization_profile(profile)
        blob = builder.build_serialized_network(network, config)
        if blob is None:
            raise RuntimeError(
                "TensorRT engine build failed (see the log above). If it ran out of memory, "
                "lower workspace_mb or the resolution."
            )
        return bytes(blob)

    def load(self, height: int, width: int) -> None:
        """Build or load the engine for this resolution and warm it up."""
        import time

        import tensorrt as trt

        shapes = self._profile_shapes(height, width)
        if self._onnx_override is not None:
            onnx_path = self._onnx_override
            if not onnx_path.is_file():
                raise FileNotFoundError(
                    f"ONNX model {onnx_path} not found; run `vidpipe int8` first."
                )
        else:
            name = f"{type(self._model).__name__}_{model_fingerprint(self._model)}_{self.precision}"
            onnx_path = self._root / "models" / f"{name}.onnx"
            if not onnx_path.is_file():
                export_onnx(self._model, onnx_path, height, width, dtype=self.dtype)
        onnx_bytes = onnx_path.read_bytes()
        props = torch.cuda.get_device_properties(0)
        key = engine_cache_key(
            onnx_bytes,
            props.name,
            (props.major, props.minor),
            trt.__version__,
            self.label,
            tuple(shapes),
            self.workspace_mb,
            self.opt_level,
        )
        self.engine_path = self._root / "engines" / f"{key}.engine"
        self.engine_path.parent.mkdir(parents=True, exist_ok=True)
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine = None
        self.cache_hit = False
        if self.engine_path.is_file():
            engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
            if engine is None:
                log.warning("engine %s failed to deserialise; rebuilding", self.engine_path.name)
                self.engine_path.unlink()
            else:
                self.cache_hit = True
        if engine is None:
            t0 = time.perf_counter()
            blob = self._build(onnx_bytes, shapes, trt)
            self.build_seconds = time.perf_counter() - t0
            tmp = self.engine_path.with_suffix(".tmp")
            tmp.write_bytes(blob)
            tmp.replace(self.engine_path)
            engine = runtime.deserialize_cuda_engine(blob)
            log.info("built engine %s in %.1f s", self.engine_path.name, self.build_seconds)
        self._runtime, self._engine = runtime, engine
        self._context = engine.create_execution_context()
        self._check_io_dtype(engine)
        self.layer_report_path = self._dump_layer_report(engine, key, trt)
        self.infer(torch.zeros(1, 3, height, width, dtype=self.dtype, device=self.device))
        torch.cuda.synchronize()

    def _check_io_dtype(self, engine: Any) -> None:
        got = _TRT_TO_TORCH.get(engine.get_tensor_dtype(INPUT_NAME).name)
        if got != self.dtype:
            raise RuntimeError(
                f"engine input dtype {got} does not match runner precision {self.dtype}."
            )

    def _dump_layer_report(self, engine: Any, key: str, trt: Any) -> Path:
        path = self._root / "reports" / f"trt_layers_{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        inspector = engine.create_engine_inspector()
        path.write_text(
            inspector.get_engine_information(trt.LayerInformationFormat.JSON), encoding="utf-8"
        )
        return path

    # -- run -------------------------------------------------------------------

    def infer(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """Run the engine on the current torch stream. See the module docstring."""
        if self._context is None:
            raise RuntimeError("TrtRunner.load() must be called before infer().")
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
        ctx = self._context
        ctx.set_input_shape(INPUT_NAME, tuple(x.shape))
        ctx.set_tensor_address(INPUT_NAME, x.data_ptr())
        ctx.set_tensor_address(OUTPUT_NAME, out.data_ptr())
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 returned failure; check the log.")
        return out

    def close(self) -> None:
        """Release the context and engine."""
        self._context = None
        self._engine = None
