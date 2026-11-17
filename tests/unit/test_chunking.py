"""Chunk planning and checkpoint/resume."""

from __future__ import annotations

from pathlib import Path

import pytest

from vidpipe.pipeline.chunking import (
    Chunk,
    load_checkpoint,
    make_job_key,
    plan_chunks,
    record_chunk,
    resume_plan,
    save_checkpoint,
)


def test_plan_splits_on_keyframes_and_covers_everything() -> None:
    keys = list(range(0, 100, 10))
    chunks = plan_chunks(keys, 100, 25)
    assert [(c.start, c.end) for c in chunks] == [(0, 30), (30, 60), (60, 90), (90, 100)]
    assert sum(c.end - c.start for c in chunks) == 100
    assert all(c.start in keys for c in chunks)


def test_plan_single_chunk_and_errors() -> None:
    assert plan_chunks([0], 50, 10) == [Chunk(0, 0, 50)]
    with pytest.raises(ValueError, match="frame 0"):
        plan_chunks([5, 10], 50, 10)
    with pytest.raises(ValueError, match="beyond"):
        plan_chunks([0, 60], 50, 10)
    with pytest.raises(ValueError, match="positive"):
        plan_chunks([0], 0, 10)


def test_checkpoint_resume_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x" * 10)
    key = make_job_key(src, {"model": "identity"})
    chunks = plan_chunks([0, 10, 20], 30, 10)
    cp_path = tmp_path / "cp.json"
    cp = load_checkpoint(cp_path, key)
    assert resume_plan(chunks, cp) == chunks
    out0 = tmp_path / "c0.bin"
    out0.write_bytes(b"chunk0")
    record_chunk(cp_path, cp, chunks[0], out0)
    cp2 = load_checkpoint(cp_path, key)
    assert [c.index for c in resume_plan(chunks, cp2)] == [1, 2]
    out0.write_bytes(b"corrupt")  # altered output must be redone
    assert [c.index for c in resume_plan(chunks, cp2)] == [0, 1, 2]
    out0.unlink()
    assert len(resume_plan(chunks, cp2)) == 3


def test_checkpoint_from_other_job_is_refused(tmp_path: Path) -> None:
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x")
    cp_path = tmp_path / "cp.json"
    save_checkpoint(cp_path, load_checkpoint(cp_path, make_job_key(src, {"a": 1})))
    with pytest.raises(ValueError, match="different job"):
        load_checkpoint(cp_path, make_job_key(src, {"a": 2}))
    assert not list(tmp_path.glob("*.tmp"))  # atomic write left no temp file
