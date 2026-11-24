"""Benchmark matrix: what to run, and in what order.

The default matrix is the standard benchmark matrix. ``expand`` lists every configuration;
``schedule`` orders the runs *interleaved* (A, B, C, A, B, C, ...) so slow drift
(laptop temperature, background load) hits all configurations alike instead of
penalising whichever ran last.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from vidpipe.config import PRESETS, config_dir


class Workload(BaseModel):
    """A model and the input resolutions it is run at."""

    model_config = ConfigDict(extra="forbid")
    model: str
    presets: list[str]


class MatrixConfig(BaseModel):
    """A benchmark matrix loaded from ``configs/matrix/<name>.yaml``."""

    model_config = ConfigDict(extra="forbid")
    name: str
    pipelines: list[str]
    workloads: list[Workload]
    input_codecs: list[str]
    output_codec: str
    clips: list[str]
    runs: int = 5
    warmup_frames: int = 60
    measured_frames: int = 600


@dataclass(frozen=True)
class RunSpec:
    """One configuration (all of its runs share this)."""

    pipeline: str
    model: str
    preset: str
    clip: str
    input_codec: str
    output_codec: str

    def label(self) -> str:
        """Short unique name, used in file names and logs."""
        pid = self.pipeline.replace("/", "-")
        return f"{pid}_{self.model}_{self.preset}_{self.clip}_{self.input_codec}"


def load_matrix(name_or_path: str | Path) -> MatrixConfig:
    """Load a matrix by name (``"default"``) or by YAML path."""
    path = Path(name_or_path)
    if not (path.suffix in (".yaml", ".yml") and path.is_file()):
        path = config_dir() / "matrix" / f"{name_or_path}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no matrix {name_or_path!r} (looked for {path}).")
    matrix = MatrixConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    for w in matrix.workloads:
        for p in w.presets:
            if p not in PRESETS:
                raise ValueError(
                    f"matrix {matrix.name}: unknown preset {p!r}; use {sorted(PRESETS)}."
                )
    return matrix


def expand(
    matrix: MatrixConfig,
    pipelines: list[str] | None = None,
    models: list[str] | None = None,
) -> list[RunSpec]:
    """Every configuration in the matrix, optionally filtered by pipeline id and model."""
    specs = [
        RunSpec(pid, w.model, preset, clip, codec, matrix.output_codec)
        for pid in matrix.pipelines
        if pipelines is None or pid in pipelines
        for w in matrix.workloads
        if models is None or w.model in models
        for preset in w.presets
        for clip in matrix.clips
        for codec in matrix.input_codecs
    ]
    if not specs:
        raise ValueError("the filters removed every configuration from the matrix.")
    return specs


def schedule(configs: list[RunSpec], runs: int) -> list[tuple[RunSpec, int]]:
    """Interleaved order: all configurations once, then again, ``runs`` times."""
    if runs < 1:
        raise ValueError("runs must be at least 1.")
    return [(c, r) for r in range(runs) for c in configs]
