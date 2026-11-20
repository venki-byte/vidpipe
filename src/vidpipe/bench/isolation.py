"""Run each benchmark run in a fresh worker process.

Why: runs that share one process inherit each other's state: cached allocations, ONNX
Runtime arenas, autotuned kernels, TensorRT contexts. On a 4 GB card that state is large
enough to change the result, and device-wide VRAM figures cannot tell one run's memory
from another's. A fresh process per run gives every run the same starting state, and the
parent (which never touches CUDA) makes any VRAM in use before a run attributable to other
applications.

Protocol: the parent writes the ``JobSpec`` as JSON, runs
``python -m vidpipe bench-worker <spec.json> <result.json>``, and reads back the run
statistics. Start-up (imports, engine load, warm-up inside ``load``) happens before the
first frame and is outside the measured window, exactly as in-process.

Ownership: the worker owns every GPU resource of its run and releases all of it by exiting.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vidpipe.pipeline.executor import RunStats

log = logging.getLogger(__name__)

WORKER_TIMEOUT_S = 3600.0
_STATS_FIELDS = (
    "frames_out",
    "wall_s",
    "stage_s",
    "stage_calls",
    "group_s",
    "completions",
    "cancelled",
    "mode",
    "queue_wait_s",
    "group_cumulative",
)


@dataclass
class JobRecord:
    """What the parent needs from a worker run (mirrors ``build.JobResult``)."""

    stats: RunStats
    fallbacks: list[str]
    frames_in: int | None
    torch_peak_mb: float | None
    output_path: Path
    notes: dict[str, Any] = field(default_factory=dict)


def spec_to_dict(spec: Any) -> dict[str, Any]:
    """Serialise a ``JobSpec`` to JSON-safe data."""
    return {
        "pipeline": spec.pipeline.model_dump(),
        "model": spec.model,
        "input_path": str(spec.input_path),
        "output_path": str(spec.output_path),
        "warmup_frames": spec.warmup_frames,
        "max_frames": spec.max_frames,
        "trace_path": None if spec.trace_path is None else str(spec.trace_path),
        "weights_dir": None if spec.weights_dir is None else str(spec.weights_dir),
        "start_frame": spec.start_frame,
    }


def spec_from_dict(data: dict[str, Any]) -> Any:
    """Rebuild a ``JobSpec`` from ``spec_to_dict`` output."""
    from vidpipe.config import PipelineConfig
    from vidpipe.pipeline.build import JobSpec

    def path(v: str | None) -> Path | None:
        return None if v is None else Path(v)

    return JobSpec(
        pipeline=PipelineConfig.model_validate(data["pipeline"]),
        model=data["model"],
        input_path=Path(data["input_path"]),
        output_path=Path(data["output_path"]),
        warmup_frames=int(data["warmup_frames"]),
        max_frames=data["max_frames"],
        trace_path=path(data["trace_path"]),
        weights_dir=path(data["weights_dir"]),
        start_frame=int(data.get("start_frame", 0)),
    )


def result_to_dict(result: Any, sync_mode: str) -> dict[str, Any]:
    """Serialise a ``JobResult`` (only plain data; no GPU objects)."""
    stats = {name: getattr(result.stats, name) for name in _STATS_FIELDS}
    return {
        "stats": stats,
        "fallbacks": list(result.fallbacks),
        "frames_in": result.frames_in,
        "torch_peak_mb": result.torch_peak_mb,
        "output_path": str(result.output_path),
        "sync_mode": sync_mode,
    }


def record_from_dict(data: dict[str, Any]) -> JobRecord:
    """Rebuild a ``JobRecord`` from ``result_to_dict`` output."""
    s = data["stats"]
    stats = RunStats(
        frames_out=s["frames_out"],
        wall_s=s["wall_s"],
        stage_s=s["stage_s"],
        stage_calls=s["stage_calls"],
        group_s=s["group_s"],
        completions=[(int(i), float(t)) for i, t in s["completions"]],
        cancelled=s["cancelled"],
        mode=s["mode"],
        queue_wait_s=s["queue_wait_s"],
        group_cumulative=s["group_cumulative"],
    )
    return JobRecord(
        stats=stats,
        fallbacks=list(data["fallbacks"]),
        frames_in=data["frames_in"],
        torch_peak_mb=data["torch_peak_mb"],
        output_path=Path(data["output_path"]),
        notes={"sync_mode": data.get("sync_mode")},
    )


def worker_main(spec_path: Path, result_path: Path) -> None:
    """Entry point of the worker process: run one job, write its statistics."""
    from vidpipe.cuda_setup import apply_sync_mode
    from vidpipe.pipeline.build import run_job

    mode = apply_sync_mode()  # before any CUDA call in this process
    spec = spec_from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    result = run_job(spec)
    result_path.write_text(json.dumps(result_to_dict(result, mode)), encoding="utf-8")


def run_job_isolated(spec: Any) -> JobRecord:
    """Run ``spec`` in a fresh ``python -m vidpipe bench-worker`` process."""
    with tempfile.TemporaryDirectory(prefix="vidpipe-run-") as tmp:
        spec_path, result_path = Path(tmp) / "spec.json", Path(tmp) / "result.json"
        spec_path.write_text(json.dumps(spec_to_dict(spec)), encoding="utf-8")
        cmd = [sys.executable, "-m", "vidpipe", "bench-worker", str(spec_path), str(result_path)]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=WORKER_TIMEOUT_S, check=False
        )
        if proc.returncode != 0 or not result_path.is_file():
            tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
            raise RuntimeError(f"benchmark worker failed (exit {proc.returncode}):\n{tail}")
        return record_from_dict(json.loads(result_path.read_text(encoding="utf-8")))
