"""Chunked, resumable jobs: split at key frames, checkpoint, concatenate without re-encoding.

``run_chunked`` plans chunks (``chunking.plan_chunks``), skips chunks the checkpoint
already holds (after verifying their files), runs the rest one by one through an
injected ``run_chunk`` callable, records each finished chunk atomically, and finally
concatenates every chunk file in order into the output. Killing the process between
or during chunks loses at most the chunk in flight; a restart redoes only that one.

A partially written chunk file is never trusted: it is only recorded after
``run_chunk`` returns, and the checkpoint stores its SHA-256.

``make_chunk_runner`` builds the real ``run_chunk`` (one ``run_job`` per chunk with a
frame range). Decoding to a chunk start discards earlier frames; a seek to the key
frame would be faster and is a Phase 6 candidate (not measured).
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from vidpipe.pipeline.chunking import (
    Chunk,
    Concatenator,
    load_checkpoint,
    make_job_key,
    plan_chunks,
    record_chunk,
    resume_plan,
)

log = logging.getLogger(__name__)

RunChunk = Callable[[Chunk, Path], None]


def keyframe_indices(path: Path) -> tuple[list[int], int]:
    """Return ``(key frame indices, total frames)`` for a video (needs PyAV)."""
    from vidpipe.io.decode import key_frame_pts, read_all_pts

    all_pts = read_all_pts(path)
    index_of = {p: i for i, p in enumerate(all_pts)}
    return [index_of[p] for p in key_frame_pts(path) if p in index_of], len(all_pts)


def run_chunked(
    input_path: Path,
    output_path: Path,
    work_dir: Path,
    chunk_len: int,
    keyframes: Sequence[int],
    total_frames: int,
    run_chunk: RunChunk,
    concat: Concatenator,
    params: dict[str, object] | None = None,
) -> list[Chunk]:
    """Run (or resume) a chunked job; return the chunks that were processed this time.

    ``params`` identify the job (model, pipeline, ...): a checkpoint from a different
    input or parameters is refused rather than silently reused.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    chunks = plan_chunks(keyframes, total_frames, chunk_len)
    cp_path = work_dir / "checkpoint.json"
    cp = load_checkpoint(cp_path, make_job_key(input_path, params or {}))
    todo = resume_plan(chunks, cp)
    log.info(
        "%d chunks planned, %d already done, %d to do",
        len(chunks),
        len(chunks) - len(todo),
        len(todo),
    )
    for chunk in todo:
        out = work_dir / f"chunk_{chunk.index:05d}.mp4"
        run_chunk(chunk, out)
        record_chunk(cp_path, cp, chunk, out)
    concat([work_dir / f"chunk_{c.index:05d}.mp4" for c in chunks], output_path)
    return todo


def make_chunk_runner(spec: object, cancel: object | None = None) -> RunChunk:
    """A ``run_chunk`` that runs one ``run_job`` per chunk, writing the chunk to ``out``."""
    from vidpipe.pipeline.build import run_job

    def run(chunk: Chunk, out: Path) -> None:
        part = dataclasses.replace(
            spec,  # type: ignore[type-var]
            output_path=out,
            start_frame=chunk.start,
            max_frames=chunk.end - chunk.start,
            trace_path=None,
        )
        result = run_job(part, cancel)  # type: ignore[arg-type]
        if result.stats.cancelled:
            raise RuntimeError(f"chunk {chunk.index} was cancelled; it will be redone on resume.")

    return run
