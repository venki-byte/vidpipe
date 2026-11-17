"""Typed configuration: pipeline variants, resolution presets, file locations.

A pipeline variant (A to E in PLAN.md section 5) is a ``PipelineConfig`` loaded
from ``configs/pipelines/<ID>.yaml``. There are no magic constants in the stage
code: every choice that differs between variants is a field here.

Device: none. Pure data and path logic.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

# (width, height) of each input preset. Output is input times the model's upscale.
PRESETS: dict[str, tuple[int, int]] = {
    "p540": (960, 540),
    "p720": (1280, 720),
    "p1080": (1920, 1080),
}

CONFIG_DIR_ENV = "VIDPIPE_CONFIG_DIR"


def repo_root() -> Path:
    """Repository root (the directory holding ``configs/`` and ``artifacts/``)."""
    return Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    """Directory holding ``pipelines/`` and ``matrix/``; ``VIDPIPE_CONFIG_DIR`` overrides it."""
    override = os.environ.get(CONFIG_DIR_ENV)
    return Path(override) if override else repo_root() / "configs"


def artifacts_dir() -> Path:
    """Git-ignored directory for clips, weights, engines, traces and bench outputs."""
    return repo_root() / "artifacts"


def default_clip_dir() -> Path:
    """Where ``vidpipe assets make`` writes the generated test clips."""
    return artifacts_dir() / "clips"


class PipelineConfig(BaseModel):
    """One pipeline variant. See PLAN.md section 5 for the five standard ones."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    decode: Literal["cpu", "nvdec"]
    preprocess: Literal["numpy_f32_pageable", "torch_u8_pinned", "torch_gpu", "kernel_gpu"]
    runner: Literal["torch", "ort", "trt"]
    precision: Literal["fp32", "fp16"]
    encode: Literal["cpu", "nvenc"]
    execution: Literal["sequential", "overlapped"]
    queue_depth: int = 2
    pool_size: int | None = None
    output_codec: Literal["hevc", "h264"] = "hevc"
    encoder_preset: str | None = None


def clip_filename(clip: str, preset: str, codec: str, bit_depth: int = 8) -> str:
    """Name of a generated clip, e.g. ``testsrc2_p540_h264.mp4`` or ``..._hevc10.mp4``."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}. Choose one of {sorted(PRESETS)}.")
    suffix = codec if bit_depth == 8 else f"{codec}{bit_depth}"
    return f"{clip}_{preset}_{suffix}.mp4"


def available_pipeline_ids() -> list[str]:
    """Pipeline ids that have a YAML file in the config directory."""
    folder = config_dir() / "pipelines"
    return sorted(p.stem for p in folder.glob("*.yaml")) if folder.is_dir() else []


def load_pipeline_config(id_or_path: str | Path) -> PipelineConfig:
    """Load a pipeline by id (``"D"``) or by path to a YAML file."""
    path = Path(id_or_path)
    if not (path.suffix in (".yaml", ".yml") and path.is_file()):
        path = config_dir() / "pipelines" / f"{id_or_path}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"no pipeline config for {id_or_path!r}. Available ids: "
            f"{available_pipeline_ids() or 'none (is the configs/ directory present?)'}."
        )
    try:
        return PipelineConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except ValidationError as exc:
        raise ValueError(f"{path} is not a valid pipeline config:\n{exc}") from exc
