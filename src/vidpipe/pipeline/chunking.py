"""Chunked processing at key-frame boundaries, with a resumable checkpoint.

A long job is split into chunks that start on key frames, so each chunk decodes
independently and finished chunks can be concatenated without re-encoding. A JSON
checkpoint records finished chunks (output path, frame count, SHA-256). After a
crash, ``resume_plan`` returns only the chunks still to do, after verifying the
finished ones still exist and match their hash. The checkpoint is written
atomically (temp file + ``os.replace``) so a crash never leaves it half-written.

Pure logic: no PyAV. Concatenation itself is behind the ``Concatenator`` protocol
(implemented by ``vidpipe.io.mux.concat_chunks``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class Chunk:
    """Frames ``[start, end)`` by presentation index; ``start`` is a key frame."""

    index: int
    start: int
    end: int


class Concatenator(Protocol):
    """Joins chunk files into one output without re-encoding."""

    def __call__(self, chunk_paths: Sequence[Path], out_path: Path) -> None:
        """Concatenate ``chunk_paths`` in order into ``out_path``."""


def plan_chunks(keyframes: Sequence[int], total_frames: int, target_len: int) -> list[Chunk]:
    """Split ``total_frames`` at key frames into chunks of at least ``target_len`` frames.

    ``keyframes`` are frame indices (must include 0). A chunk ends at the first key
    frame at or after ``start + target_len``; the last chunk takes the rest.
    """
    if total_frames <= 0:
        raise ValueError("total_frames must be positive.")
    if target_len <= 0:
        raise ValueError("target_len must be positive.")
    keys = sorted(set(keyframes))
    if not keys or keys[0] != 0:
        raise ValueError("the first key frame must be frame 0; the stream cannot be chunked.")
    if keys[-1] >= total_frames:
        raise ValueError(f"key frame {keys[-1]} is beyond the {total_frames} frames.")
    bounds = [0]
    for k in keys[1:]:
        if k - bounds[-1] >= target_len:
            bounds.append(k)
    bounds.append(total_frames)
    return [Chunk(i, bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class FinishedChunk:
    """A completed chunk recorded in the checkpoint."""

    index: int
    path: str
    frames: int
    sha256: str


@dataclass
class Checkpoint:
    """Job identity plus finished chunks."""

    job_key: str
    chunks: list[FinishedChunk] = field(default_factory=list)
    version: int = CHECKPOINT_VERSION


def make_job_key(input_path: Path, params: dict[str, object]) -> str:
    """Identify a job by input file (path, size, mtime) and its parameters."""
    st = input_path.stat()
    blob = json.dumps(
        {"p": str(input_path.resolve()), "s": st.st_size, "m": st.st_mtime_ns, "params": params},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def save_checkpoint(path: Path, cp: Checkpoint) -> None:
    """Write the checkpoint atomically."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(asdict(cp), indent=2), encoding="utf-8")
    tmp.replace(path)


def load_checkpoint(path: Path, job_key: str) -> Checkpoint:
    """Load a checkpoint, or start empty if absent. Refuses one from a different job."""
    if not path.is_file():
        return Checkpoint(job_key)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"{path} has checkpoint version {raw.get('version')}; delete it to restart."
        )
    if raw["job_key"] != job_key:
        raise ValueError(
            f"{path} belongs to a different job (input file or parameters changed). "
            "Delete it to start over, or restore the original input."
        )
    return Checkpoint(raw["job_key"], [FinishedChunk(**c) for c in raw["chunks"]])


def record_chunk(path: Path, cp: Checkpoint, chunk: Chunk, out: Path) -> None:
    """Mark ``chunk`` finished (hashing its output) and persist the checkpoint."""
    cp.chunks = [c for c in cp.chunks if c.index != chunk.index]
    cp.chunks.append(
        FinishedChunk(chunk.index, str(out), chunk.end - chunk.start, file_sha256(out))
    )
    save_checkpoint(path, cp)


def resume_plan(chunks: Sequence[Chunk], cp: Checkpoint) -> list[Chunk]:
    """Chunks still to do. A finished chunk whose file is missing or altered is redone."""
    done: set[int] = set()
    for fc in cp.chunks:
        p = Path(fc.path)
        if p.is_file() and file_sha256(p) == fc.sha256:
            done.add(fc.index)
    return [c for c in chunks if c.index not in done]
