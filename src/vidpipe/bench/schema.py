"""Results schema, version 1 (PLAN.md section 8).

One JSON file per benchmark invocation lives in ``results/``. Every number in
the README and docs is read back from these files by ``vidpipe report``; none
is typed by hand. The schema is versioned: a reader refuses a file whose
``schema`` it does not know, rather than guessing (ADR 0007).

Fields that were not measured are ``None`` (JSON ``null``), never zero, so
"not measured" cannot be mistaken for a measurement.

Device: CPU. Pure data; no GPU dependency.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1

STAGE_NAMES = ("decode", "to_rgb", "infer", "to_nv12", "encode", "queue_wait")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class Environment(_Strict):
    """Where a result was measured."""

    os: str
    python: str
    cpu: str | None = None
    gpu: str
    vram_mb: int
    driver: str
    torch: str | None = None
    onnxruntime: str | None = None
    tensorrt: str | None = None
    pynvvideocodec: str | None = None
    cupy: str | None = None
    av: str | None = None
    on_mains_power: bool | None = None


class StageMs(_Strict):
    """Mean milliseconds per frame attributed to each stage (see docs/explain/timing.md)."""

    decode: float = 0.0
    to_rgb: float = 0.0
    infer: float = 0.0
    to_nv12: float = 0.0
    encode: float = 0.0
    queue_wait: float = 0.0


class Quality(_Strict):
    """Quality of the output against the reference; None when not measured."""

    psnr_vs_reference_db: float | None = None
    ssim_vs_reference: float | None = None
    frames_compared: int | None = None


class RunResult(_Strict):
    """One run of one configuration."""

    pipeline: str
    model: str
    precision: Literal["fp32", "fp16", "int8", "mixed"]
    preset: str
    clip: str
    input_codec: str
    output_codec: str
    run_index: int = Field(ge=0)
    frames: int = Field(ge=0)
    warmup_frames: int = Field(default=0, ge=0)
    fps: float
    frame_ms_p50: float
    frame_ms_p95: float
    wall_s: float | None = None
    stage_ms: StageMs = Field(default_factory=StageMs)
    vram_peak_mb: int | None = None
    torch_peak_mb: int | None = None
    power_w_mean: float | None = None
    temp_c_max: int | None = None
    gpu_util_mean: float | None = None
    dec_util_mean: float | None = None
    enc_util_mean: float | None = None
    throttled: bool | None = None
    fallbacks: list[str] = Field(default_factory=list)
    quality: Quality = Field(default_factory=Quality)
    notes: dict[str, str | float | int | bool | None] = Field(default_factory=dict)


class ResultsFile(_Strict):
    """Top level of a results JSON file."""

    schema_version: int = Field(default=SCHEMA_VERSION, alias="schema")
    created: str
    git_commit: str
    command: str | None = None
    environment: Environment
    runs: list[RunResult] = Field(default_factory=list)
    failures: list[dict[str, str]] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def now_iso() -> str:
    """Current UTC time as an ISO-8601 string with a seconds resolution."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def git_commit(repo: Path | None = None) -> str:
    """Return the current commit SHA, suffixed with ``-dirty`` if the tree has changes.

    Returns ``"unknown"`` when git is unavailable; a result is still written,
    but it is visibly not tied to a commit.
    """
    cwd = str(repo) if repo is not None else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def write_results(results: ResultsFile, path: Path) -> Path:
    """Write ``results`` to ``path`` as indented JSON and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = results.model_dump(mode="json", by_alias=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def read_results(path: Path) -> ResultsFile:
    """Read and validate a results file, refusing unknown schema versions."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    version = raw.get("schema") if isinstance(raw, dict) else None
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"{path} has results schema {version!r}; this version of vidpipe reads schema "
            f"{SCHEMA_VERSION}. Regenerate the file with `vidpipe bench`."
        )
    return ResultsFile.model_validate(raw)
